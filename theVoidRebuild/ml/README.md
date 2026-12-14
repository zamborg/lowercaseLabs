The bundled classifier is minuva/MiniLMv2-goemotions-v2 at revision
3e59ad6fd4ae23daec0df463e2734d8ddf0039a8 (Apache-2.0), a six-layer MiniLMv2
RoBERTa classifier with all 28 GoEmotions labels. It runs with Core ML CPU-only;
there is no Metal work to suspend when the app backgrounds, no model download,
and no user text sent to a server.

Reproduce from this directory's parent:

    uv venv ml/.venv --python 3.11
    uv pip install --python ml/.venv/bin/python -r ml/requirements.txt
    ml/.venv/bin/python ml/convert.py
    VOID_SIM='Void Sol' ml/evaluate.sh

The conversion pins model and tokenizer revision. Embeddings use int4 blocks of
32 values, matrix weights use per-channel int8, arithmetic stays float32. This
keeps the package below 30 MB and avoids float16 attention-mask overflow/NaNs.
The fixed 96-token byte-BPE tokenizer is implemented in Swift and compared with
pinned Hugging Face token IDs, including punctuation, accents, emoji and CJK.
Core ML needs no Swift package. The Python tools are conversion dependencies only.

checkins.json is the unchanged 40-case hand-written quadrant eval (10 per
quadrant). The matching Swift cases run against the bundled model, including its
tokenizer, probability mapping, uncertainty threshold and 300 ms deadline. Accuracy counts abstentions as incorrect. The 70% floor is
an initial regression floor, not a clinical or psychological claim. This is a
quiet optional suggestion that the user can always override.

GoEmotions has no explicit calm/low-energy-positive class. In this eval the model
often labels calm or relief as joy; the fixed label map cannot repair that input
classification. See EVIDENCE.md for measured quality and latency, including misses.
No fixture check-ins were used to train or calibrate model weights.
