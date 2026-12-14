"""Reproduce the bundled 28-label classifier. Run with ml/.venv/bin/python ml/convert.py."""
from pathlib import Path
import json
import numpy as np
import torch
import coremltools as ct
from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = 'minuva/MiniLMv2-goemotions-v2'
REVISION = '3e59ad6fd4ae23daec0df463e2734d8ddf0039a8'
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'app/Sources/Engine/Resources'
DEST.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, attn_implementation='eager').eval()
# Keep masked attention finite when Core ML lowers arithmetic to float16.
# -1e4 is already effectively zero after softmax, without fp16 overflow.
import types
def finite_mask(self, attention_mask, input_shape, device=None, dtype=None):
    return (1.0 - attention_mask[:, None, None, :].to(dtype or self.dtype)) * -10000.0
model.roberta.get_extended_attention_mask = types.MethodType(finite_mask, model.roberta)

class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = model
    def forward(self, input_ids, attention_mask):
        return torch.sigmoid(self.model(input_ids=input_ids, attention_mask=attention_mask).logits)

sample = tokenizer('I am feeling happy today.', padding='max_length', max_length=96, truncation=True, return_tensors='pt')
traced = torch.jit.trace(Classifier().eval(), (sample['input_ids'], sample['attention_mask']))
converted = ct.convert(traced, inputs=[ct.TensorType(name='input_ids', shape=(1,96), dtype=np.int32), ct.TensorType(name='attention_mask', shape=(1,96), dtype=np.int32)], outputs=[ct.TensorType(name='probabilities')], minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32)
config = OptimizationConfig(global_config=OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel'))
for op in converted._mil_program.functions['main'].operations:
    if op.op_type == 'const' and 'word_embeddings' in op.name and hasattr(op.val.val, 'shape') and len(op.val.val.shape) == 2:
        print('INT4_EMBEDDING', op.name, op.val.val.shape, flush=True)
        config.set_op_name(op.name, OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int4', granularity='per_block', block_size=32))
quantized = linear_quantize_weights(converted, config=config)
quantized.author = 'minuva (GoEmotions fine-tune), Microsoft/Nils Reimers (MiniLMv2 backbone)'
quantized.license = 'Apache-2.0'
quantized.short_description = '28-label GoEmotions classifier; 6-layer MiniLMv2; 96 byte-BPE tokens; int4 embeddings/int8 matrices, float32 CPU compute.'
quantized.user_defined_metadata['source'] = f'https://huggingface.co/{MODEL}/tree/{REVISION}'
quantized.save(str(DEST / 'GoEmotion.mlpackage'))
import shutil
from huggingface_hub import hf_hub_download
for filename in ['vocab.json', 'merges.txt']:
    shutil.copyfile(hf_hub_download(MODEL, filename, revision=REVISION), DEST / ('GoEmotionVocab.json' if filename == 'vocab.json' else 'GoEmotionMerges.txt'))
(DEST / 'GoEmotionLabels.json').write_text(json.dumps([model.config.id2label[i].split(' ')[0] for i in range(28)], indent=2))
# Reference tokens catch Swift normalization/WordPiece regressions.
cases = ['I am HAPPY!', "I'm anxious about tomorrow.", 'Café was lovely.', '你好, world', '😊', 'unbelievably exhausted']
(ROOT / 'ml/tokenizer-reference.json').write_text(json.dumps({s: tokenizer(s, truncation=True, max_length=96)['input_ids'] for s in cases}, indent=2, ensure_ascii=False))
print('MODEL_BYTES', sum(p.stat().st_size for p in (DEST / 'GoEmotion.mlpackage').rglob('*') if p.is_file()))
