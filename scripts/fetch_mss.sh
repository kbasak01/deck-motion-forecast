#!/usr/bin/env bash
# Clone the MSS toolbox (MIT, https://github.com/cybergalactic/MSS) into mss/upstream/
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d mss/upstream/.git ] || git clone https://github.com/cybergalactic/MSS.git mss/upstream
git -C mss/upstream checkout --quiet 98970f7
