import csv
import json
from collections import Counter
from pathlib import Path

test_path = Path('test.csv')
answer_path = Path('answer.csv')
with test_path.open(encoding='utf-8', newline='') as f:
    test = {row['chat_id']: row for row in csv.DictReader(f)}
with answer_path.open(encoding='utf-8', newline='') as f:
    reader = csv.reader(f, strict=True)
    assert next(reader) == ['chat_id', 'target_price']
    output = list(reader)
assert len(test) == len(output) == 3349
assert Counter(row[0] for row in output) == Counter(test.keys())
counts = Counter()
for chat_id, price in output:
    assert price and price == price.strip()
    row = test[chat_id]
    counts[row['vertical'], price == 'NONE'] += 1
    if price != 'NONE':
        assert not price.endswith('?')
        assert any(not msg['side'] and price in msg['text'] for msg in json.loads(row['payload']))
raw = answer_path.read_text(encoding='utf-8')
assert raw.startswith('chat_id,target_price\n')
print(f'Validated {len(output)} rows, {answer_path.stat().st_size} bytes')
for v in sorted(set(row['vertical'] for row in test.values())):
    print(v, counts[v,False], counts[v,True])
print(f'{sum("," in z[1] for z in output)} amounts contain commas')
