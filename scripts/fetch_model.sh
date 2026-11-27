#!/usr/bin/env bash
# Downloads the Franka Research 3 and Franka hand MuJoCo models from DeepMind's mujoco_menagerie
# (Apache 2.0) into assets_fr3/. Needs git.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie "$tmp/menagerie"
rm -rf assets_fr3
cp -r "$tmp/menagerie/franka_fr3" assets_fr3
cp "$tmp/menagerie/franka_emika_panda/hand.xml" assets_fr3/hand.xml
cp -n "$tmp/menagerie/franka_emika_panda/assets/"* assets_fr3/assets/
rm -rf "$tmp"
echo "model files ready in assets_fr3/"
