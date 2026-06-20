#!/usr/bin/env python3
"""Build a static filmstrip PNG from a navigation GIF (for the slides — PDFs can't play GIFs).
Usage: python make_filmstrip.py figures/gifs/ep1_succ.gif figures/nav_filmstrip.png [n_frames]
"""
import sys, os
from PIL import Image, ImageDraw, ImageSequence, ImageFont


def filmstrip(gif_path, out_path, n=5, pad=6):
    im = Image.open(gif_path)
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
    if not frames:
        raise SystemExit(f"no frames in {gif_path}")
    T = len(frames)
    idx = [round(i * (T - 1) / (n - 1)) for i in range(n)] if T >= n else list(range(T))
    sel = [frames[i] for i in idx]
    w, h = sel[0].size
    scale = max(1, 140 // w)  # upscale small mazes for crispness
    if scale > 1:
        sel = [f.resize((w * scale, h * scale), Image.NEAREST) for f in sel]
        w, h = sel[0].size
    barH = 22
    strip = Image.new("RGB", (n * w + (n + 1) * pad, h + 2 * pad + barH), "white")
    d = ImageDraw.Draw(strip)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for k, (f, i) in enumerate(zip(sel, idx)):
        x = pad + k * (w + pad)
        strip.paste(f, (x, pad + barH))
        d.rectangle([x - 1, pad + barH - 1, x + w, pad + barH + h], outline=(120, 120, 120))
        cap = "start" if k == 0 else ("GOAL" if k == n - 1 else f"step {i}")
        d.text((x + 3, 3), cap, fill=(40, 40, 40), font=font)
        if k < n - 1:
            ay = pad + barH + h // 2
            d.text((x + w + pad // 2 - 3, ay - 8), "->", fill=(200, 80, 30), font=font)
    strip.save(out_path)
    print("wrote", out_path, strip.size, "from", T, "frames")


if __name__ == "__main__":
    gif = sys.argv[1] if len(sys.argv) > 1 else "figures/gifs/ep1_succ.gif"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures/nav_filmstrip.png"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    filmstrip(gif, out, n)
