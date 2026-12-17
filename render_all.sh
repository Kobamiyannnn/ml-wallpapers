#!/usr/bin/env bash
# Render every wallpaper (2880x1864) into wallpapers/ and the README previews into previews/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p wallpapers previews

python3 src/gradient_descent.py   wallpapers/gradient-descent.png
python3 src/gaussian_process.py   wallpapers/gaussian-process.png
python3 src/flow_matching_3d.py   wallpapers/flow-matching-3d.png
python3 src/inside_the_gradient.py wallpapers/inside-the-gradient.png --path-color white
python3 src/inside_the_gradient.py wallpapers/inside-the-gradient-navy-path.png --path-color navy
python3 src/sgd_hairs.py          wallpapers/sgd-hairs.png

python3 - << 'EOF'
from pathlib import Path
from PIL import Image
for p in sorted(Path("wallpapers").glob("*.png")):
    Image.open(p).convert("RGB").resize((1440, 932), Image.LANCZOS).save(Path("previews") / (p.stem + ".jpg"), quality=90)
    print("preview", p.stem)
EOF
