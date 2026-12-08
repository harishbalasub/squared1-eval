"""Refresh Colab visualization assets from repository sources (no simulation)."""
from pathlib import Path
import zipfile
ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / 'publication/colab'
with zipfile.ZipFile(PUB/'temporal_runtime.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for folder in ('squared1', 'scripts'):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and '__pycache__' not in str(p):
                z.write(p, p.relative_to(ROOT))
    for name in ('requirements.txt', 'pyproject.toml', 'evidence/checkpoints.json'):
        z.write(ROOT/name, name)
with zipfile.ZipFile(PUB/'colab_bundle.zip') as z:
    existing = {n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(PUB/'colab_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, data in existing.items():
        if name not in ('colab/temporal_runtime.zip', 'colab/temporal_playback_example.html', 'colab/svreg_playback_example.html'):
            z.writestr(name, data)
    for name in ('temporal_runtime.zip', 'temporal_playback_example.html', 'svreg_playback_example.html'):
        z.write(PUB/name, 'colab/'+name)
print('Refreshed Colab runtime source bundle and recorded example.')
