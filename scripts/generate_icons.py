#!/usr/bin/env python3
"""Generate the Camera Restore app icons (PNG, macOS .icns, Windows .ico)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    return mask


def gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)
    for y in range(size):
        t = y / (size - 1)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        draw.line([(0, y), (size, y)], fill=color)
    return img


def star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, color, waist: float = 0.28):
    points = []
    for i in range(8):
        angle = -1.5707963 + i * 0.7853982
        radius = r if i % 2 == 0 else r * waist
        points.append((cx + radius * __import__("math").cos(angle),
                       cy + radius * __import__("math").sin(angle)))
    draw.polygon(points, fill=color)


def make_icon(size: int = 1024) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bg = gradient(size, (15, 42, 78), (12, 110, 112)).convert("RGBA")
    canvas.paste(bg, (0, 0), rounded_mask(size, int(size * 0.215)))

    d = ImageDraw.Draw(canvas)
    s = size / 1024.0

    def box(x0, y0, x1, y1):
        return (x0 * s, y0 * s, x1 * s, y1 * s)

    d.rounded_rectangle(box(330, 250, 610, 390), radius=int(46 * s), fill=(248, 250, 252, 255))
    d.rounded_rectangle(box(200, 324, 824, 806), radius=int(92 * s), fill=(248, 250, 252, 255))
    d.rounded_rectangle(box(246, 370, 778, 760), radius=int(56 * s), fill=(226, 238, 246, 255))

    cx, cy = 512 * s, 566 * s
    d.ellipse((cx - 172 * s, cy - 172 * s, cx + 172 * s, cy + 172 * s), fill=(15, 42, 78, 255))
    d.ellipse((cx - 134 * s, cy - 134 * s, cx + 134 * s, cy + 134 * s), fill=(56, 189, 248, 255))
    d.ellipse((cx - 112 * s, cy - 112 * s, cx + 112 * s, cy + 112 * s), fill=(14, 116, 144, 255))
    d.ellipse((cx - 76 * s, cy - 76 * s, cx + 76 * s, cy + 76 * s), fill=(8, 28, 56, 255))
    d.ellipse((cx - 46 * s, cy - 58 * s, cx - 8 * s, cy - 20 * s), fill=(224, 242, 254, 190))
    d.ellipse((box(690, 372, 748, 430)), fill=(251, 191, 36, 255))

    star(d, 790 * s, 250 * s, 92 * s, (253, 230, 138, 255))
    star(d, 862 * s, 196 * s, 34 * s, (255, 251, 235, 255))
    star(d, 790 * s, 250 * s, 46 * s, (255, 255, 255, 235), waist=0.34)
    return canvas


def build_icns(icon: Image.Image, target: Path) -> None:
    if sys.platform != "darwin" or not shutil.which("iconutil"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir()
        sizes = {
            "icon_16x16.png": 16, "icon_16x16@2x.png": 32,
            "icon_32x32.png": 32, "icon_32x32@2x.png": 64,
            "icon_128x128.png": 128, "icon_128x128@2x.png": 256,
            "icon_256x256.png": 256, "icon_256x256@2x.png": 512,
            "icon_512x512.png": 512, "icon_512x512@2x.png": 1024,
        }
        for name, px in sizes.items():
            icon.resize((px, px), Image.LANCZOS).save(iconset / name)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(target)], check=True)


def main() -> int:
    installer = ROOT / "installer"
    assets = ROOT / "src" / "camera_restore" / "assets"
    installer.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    icon = make_icon(1024)
    icon.save(installer / "icon.png")
    icon.resize((256, 256), Image.LANCZOS).save(assets / "icon.png")
    icon.resize((256, 256), Image.LANCZOS).save(
        installer / "AppIcon.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    build_icns(icon, installer / "AppIcon.icns")
    print("Wrote installer/icon.png, installer/AppIcon.ico, installer/AppIcon.icns, src/camera_restore/assets/icon.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
