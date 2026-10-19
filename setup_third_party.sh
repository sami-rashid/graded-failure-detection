#!/usr/bin/env bash
# Clone the AEGIS framework (MIT) at the pinned commit and add the two topology configs used here.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party
if [ ! -d third_party/AEGIS ]; then
  git clone https://github.com/kfq20/AEGIS.git third_party/AEGIS
fi
git -C third_party/AEGIS checkout ced1344
cp -r third_party_overlay/AEGIS/. third_party/AEGIS/
