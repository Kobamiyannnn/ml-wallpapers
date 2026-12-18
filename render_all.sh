#!/usr/bin/env bash
# Render every wallpaper at two sizes and the README previews:
#   wallpapers/     2880x1864 (MacBook Air 15")
#   wallpapers/4k/  3840x2160 (4K, 16:9)
#   previews/       1440x932 JPEGs of the 2880x1864 set
set -euo pipefail
cd "$(dirname "$0")"

render() {   # $1 = output folder, $2 = WIDTHxHEIGHT
  mkdir -p "$1"
  python3 src/gradient_descent.py    "$1/gradient-descent.png"              --size "$2"
  python3 src/gaussian_process.py    "$1/gaussian-process.png"              --size "$2"
  python3 src/flow_matching_3d.py    "$1/flow-matching-3d.png"              --size "$2"
  python3 src/inside_the_gradient.py "$1/inside-the-gradient.png"           --size "$2" --path-color white
  python3 src/inside_the_gradient.py "$1/inside-the-gradient-navy-path.png" --size "$2" --path-color navy
  python3 src/sgd_hairs.py           "$1/sgd-hairs.png"                     --size "$2"
}

render wallpapers    2880x1864
render wallpapers/4k 3840x2160

mkdir -p previews
python3 - << 'EOF'
from pathlib import Path
from PIL import Image
for p in sorted(Path("wallpapers").glob("*.png")):
    Image.open(p).convert("RGB").resize((1440, 932), Image.LANCZOS).save(Path("previews") / (p.stem + ".jpg"), quality=90)
    print("preview", p.stem)
EOF
