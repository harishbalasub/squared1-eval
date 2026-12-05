"""Find exactly the fixed epoch-300 checkpoint, never the best-success checkpoint."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
paths=sorted(a.run.glob('*/models/model_epoch_300*.pth'))
if len(paths)!=1:raise RuntimeError(f'Expected exactly one final checkpoint; found {paths}')
print(paths[0].resolve())
