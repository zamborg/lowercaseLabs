"""Map the live SwiftData/Core Data model dump with Apple's documented CloudKit mapping."""
import json
from pathlib import Path
root = Path(__file__).resolve().parent
model = json.loads((root / 'checkin-managed-model.json').read_text())
# NSAttributeType raw values from the SDK. Unknown/new types must be reviewed.
types = {100: 'INT64', 200: 'INT64', 300: 'INT64', 400: 'DOUBLE', 500: 'DOUBLE', 600: 'DOUBLE',
         700: 'STRING', 800: 'INT64', 900: 'TIMESTAMP', 1000: 'BYTES', 1100: 'STRING', 1200: 'STRING', 1800: 'BYTES'}
lines = []
for entity in model:
    assert not entity['relationships'], 'New relationships need an explicit CloudKit schema review'
    fields = {'CD_entityName': 'STRING QUERYABLE SEARCHABLE SORTABLE'}
    for attribute in entity['attributes']:
        if attribute['transient']:
            continue
        kind = attribute['type']
        mapped = types[kind]
        if mapped == 'STRING':
            mapped += ' QUERYABLE SEARCHABLE SORTABLE'
        elif mapped in ('INT64', 'DOUBLE', 'TIMESTAMP'):
            mapped += ' QUERYABLE SORTABLE'
        fields['CD_' + attribute['name']] = mapped
        # UUID/URI map to strings but are NOT variable-length String attributes.
        if kind in (700, 1000, 1800):
            fields['CD_' + attribute['name'] + '_ckAsset'] = 'ASSET'
    lines.append('    RECORD TYPE CD_' + entity['name'] + ' (')
    lines += [f'        {name:<25} {kind},' for name, kind in sorted(fields.items())]
    lines += ['        "___createTime" TIMESTAMP,', '        "___createdBy" REFERENCE,',
              '        "___etag" STRING,', '        "___modTime" TIMESTAMP,',
              '        "___modifiedBy" REFERENCE,', '        "___recordID" REFERENCE,',
              '        GRANT READ, WRITE TO "_creator",', '        GRANT CREATE TO "_icloud"', '    );', '']
(root / 'checkin-derived.ckdb').write_text('DEFINE SCHEMA\n\n' + '\n'.join(lines))
