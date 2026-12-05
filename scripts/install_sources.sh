#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
install_source() {
  name="$1"; url="$2"; revision="$3"
  if [ ! -d "third_party/$name" ]; then git clone "$url" "third_party/$name"; fi
  if [ -n "$(git -C "third_party/$name" status --porcelain)" ]; then echo "Refusing dirty dependency: $name"; exit 1; fi
  git -C "third_party/$name" checkout --detach "$revision"
  python -m pip install --no-deps -e "third_party/$name"
}
install_source robosuite https://github.com/ARISE-Initiative/robosuite.git b9d8d3de5e3dfd1724f4a0e6555246c460407daa
install_source robomimic https://github.com/ARISE-Initiative/robomimic.git d0b37cf214bd24fb590d182edb6384333f67b661
install_source mimicgen https://github.com/NVlabs/mimicgen.git c0fbff22ba40060f05a917a80817f3f5c20731e7
python -m pip install --no-deps -e .
