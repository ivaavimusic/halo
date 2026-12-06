"""Monochrome wordmark for the MARC model card: assets/marc-wordmark-{dark,light}.png (2400x600, transparent).

dark  = ink on transparent, for light pages; light = near-white on transparent, for dark pages.
Fonts: New York (serif, macOS) for the name, Inter for the caption. Drawn at 2x and downsampled.
Run: python marc/hf/assets/make_wordmark.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SERIF = "/System/Library/Fonts/NewYork.ttf"
SANS = str(Path.home() / "Library/Fonts/Inter-Medium.ttf")
W, H, S = 2400, 600, 2  # final size and supersampling factor

THEMES = {
    "dark": {"ink": (12, 12, 14, 255), "soft": (93, 95, 104, 255), "hair": (12, 12, 14, 90)},
    "light": {"ink": (242, 242, 243, 255), "soft": (163, 165, 173, 255), "hair": (242, 242, 243, 80)},
}


def font(path, size, weight=None):
    f = ImageFont.truetype(path, size)
    if weight:
        f.set_variation_by_axes([256, weight, 0])
    return f


def spaced(draw, xy, text, fnt, fill, tracking):
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking
    return x


def spaced_len(draw, text, fnt, tracking):
    return sum(draw.textlength(ch, font=fnt) + tracking for ch in text) - tracking


def mark(draw, cx, cy, r, c, hair):
    """A decision graph: three candidates on the left, one chosen and joined to a single output."""
    lw = int(r * 0.16)
    nodes = [(cx - 2.2 * r, cy - 2.3 * r), (cx - 2.2 * r, cy), (cx - 2.2 * r, cy + 2.3 * r)]
    out = (cx + 2.2 * r, cy)
    chosen = nodes[1]
    for n in nodes:
        dx, dy = out[0] - n[0], out[1] - n[1]
        L = math.hypot(dx, dy)
        a = (n[0] + dx / L * r * 1.05, n[1] + dy / L * r * 1.05)
        b = (out[0] - dx / L * r * 1.2, out[1] - dy / L * r * 1.2)
        draw.line([a, b], fill=hair if n != chosen else c["ink"], width=lw)
    for n in nodes:
        x, y = n
        if n == chosen:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=c["ink"])
        else:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 0, 0), outline=c["ink"], width=lw)
    x, y = out
    draw.ellipse([x - r * 1.25, y - r * 1.25, x + r * 1.25, y + r * 1.25], fill=c["ink"])


def render(theme: str) -> None:
    c = THEMES[theme]
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    name_size = 196 * S
    f_reg = font(SERIF, name_size, 400)
    f_bold = font(SERIF, name_size, 760)
    f_small = font(SANS, 54 * S)
    f_cap = font(SANS, 38 * S)

    word1, word2, sup = "Singularity", "MARC", "0.8B"
    gap = 54 * S
    r = 23 * S
    mark_w = 2 * 2.2 * r + 2.5 * r
    w1 = d.textlength(word1, font=f_reg)
    w2 = spaced_len(d, word2, f_bold, 6 * S)
    ws = d.textlength(sup, font=f_small)
    total = w1 + gap + mark_w + gap + w2 + 16 * S + ws
    x0 = (W * S - total) / 2
    asc, desc = f_reg.getmetrics()
    base_y = int(H * S * 0.47)  # baseline
    top = base_y - asc

    d.text((x0, top), word1, font=f_reg, fill=c["ink"])
    x = x0 + w1 + gap
    cap_h = f_reg.getbbox("H")[3] - f_reg.getbbox("H")[1]
    mark(d, x + 2.2 * r + 0.2 * r, base_y - cap_h / 2, r, c, c["hair"])
    x += mark_w + gap
    x = spaced(d, (x, top), word2, f_bold, c["ink"], 6 * S)
    sa, _ = f_small.getmetrics()
    d.text((x + 16 * S, base_y - cap_h - 2 * S), sup, font=f_small, fill=c["soft"])

    cap = "MULTI-PROTOCOL AGENTIC REASONING & COMMERCE"
    tr = 9 * S
    cw = spaced_len(d, cap, f_cap, tr)
    cy = base_y + 96 * S
    rule_w = 120 * S
    cx = (W * S - cw) / 2
    spaced(d, (cx, cy), cap, f_cap, c["soft"], tr)
    mid = cy + (f_cap.getbbox("H")[1] + f_cap.getbbox("H")[3]) / 2
    d.line([(cx - 40 * S - rule_w, mid), (cx - 40 * S, mid)], fill=c["hair"], width=2 * S)
    d.line([(cx + cw + 40 * S, mid), (cx + cw + 40 * S + rule_w, mid)], fill=c["hair"], width=2 * S)

    img = img.resize((W, H), Image.LANCZOS)
    out = HERE / f"marc-wordmark-{theme}.png"
    img.save(out, optimize=True)
    print("wrote", out.name, img.size)


if __name__ == "__main__":
    render("dark")
    render("light")
