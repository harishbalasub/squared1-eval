"""Recompute packaged evidence; no simulator or training dependencies."""
import json,statistics
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'evidence'
e=json.loads((r/'results.json').read_text())
for key in ['historical','planning']:
 g=e[key];print(key,g['scene_start'],g['columns'])
 for row in g['rows']:print(*row)
 for label,values in zip(g['columns'][1:],zip(*[x[1:] for x in g['rows']])):print(label,statistics.mean(values),statistics.stdev(values))
