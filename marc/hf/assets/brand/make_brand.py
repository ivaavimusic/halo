"""MARC brand kit from the founder's chrome 8-wedge mark.

Outputs (out/):
  mark-chrome.png            cleaned chrome mark, transparent, 1024 square
  mark-flat-{black,white}.svg/png   one-colour vector mark (rebuilt geometry)
  mark-small.svg             small-size cut, wider gaps, for favicons
  marc-wordmark-{dark,light}.png    "Singularity [mark] MARC 0.8B", 2400x600, xMESH layout
  marc-banner.png            1500x500 dark banner
Run: ~/wt/chartenv/bin/python make_brand.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
FONTS = Path.home() / "Library/Fonts"


# ---------- 1. clean the chrome render ----------
def clean_chrome():
    im = Image.open(HERE / "mark-chrome-raw.png").convert("RGBA")
    a = np.array(im)
    x0, y0, x1, y1 = 248, 256, 1006, 1000  # main shape bbox (alpha>128 was 261,269..992,985) + margin
    keep = np.zeros(a.shape[:2], bool)
    keep[y0:y1, x0:x1] = True
    a[~keep, 3] = 0
    a[a[:, :, 3] < 6, 3] = 0
    im = Image.fromarray(a).crop(Image.fromarray(a).getbbox())
    side = int(max(im.size) * 1.08)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2), im)
    sq = sq.resize((1024, 1024), Image.LANCZOS)
    sq.save(OUT / "mark-chrome.png")
    return sq


# ---------- 2. flat vector mark ----------
def pieces(gap, radius, hole):
    """8 wedges: square split by rays from the centre to the 30%/70% points of each edge."""
    S = 256.0
    c = (S / 2, S / 2)
    t = [0.30 * S, 0.70 * S]
    # perimeter points clockwise from top-left corner
    edge_pts = [(t[0], 0), (t[1], 0), (S, t[0]), (S, t[1]), (t[1], S), (t[0], S), (0, t[1]), (0, t[0])]
    corners = {1: (S, 0), 3: (S, S), 5: (0, S), 7: (0, 0)}  # corner sits between edge_pts[i] and [i+1]
    out = []
    for i in range(8):
        p, q = edge_pts[i], edge_pts[(i + 1) % 8]
        poly = [c, p] + ([corners[i]] if i in corners else []) + [q]
        out.append(Polygon(poly))
    # rounded outer square, the overall silhouette
    sil = box(radius, radius, S - radius, S - radius).buffer(radius * 1.6, join_style=1)
    sil = sil.intersection(box(0, 0, S, S))
    centre = Polygon([(c[0], c[1])]).buffer(hole) if False else None
    res = []
    for pc in out:
        g = pc.intersection(sil)
        g = g.buffer(-(gap / 2 + radius), join_style=2).buffer(radius, join_style=1)
        if hole:
            from shapely.geometry import Point
            g = g.difference(Point(c).buffer(hole))
            g = g.buffer(-1).buffer(1, join_style=1)
        res.append(g)
    return res


def to_path(geoms):
    d = []
    for g in geoms:
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in polys:
            xs = list(p.exterior.coords)[:-1]
            d.append("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in xs) + " Z")
    return " ".join(d)


def write_svg(name, geoms, fill):
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 272 272">'
        f'<path fill="{fill}" d="{to_path(geoms)}"/></svg>\n'
    )


def raster(geoms, px, fill, bg=None, scale=1.0):
    s = px / 272 * 4 * scale
    off = px * 4 * (1 - scale) / 2
    img = Image.new("RGBA", (px * 4, px * 4), bg or (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for g in geoms:
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in polys:
            d.polygon([((x + 8) * s + off, (y + 8) * s + off) for x, y in p.exterior.coords], fill=fill)
    return img.resize((px, px), Image.LANCZOS)


# ---------- 3. lockup ----------
def grad_text(size, text, font, top, bottom, track=0):
    tmp = Image.new("L", size, 0)
    d = ImageDraw.Draw(tmp)
    x = 0
    for ch in text:
        d.text((x, 0), ch, font=font, fill=255)
        x += d.textlength(ch, font=font) + track
    bb = tmp.getbbox()
    mask = tmp.crop((0, 0, int(x - track) + 4, size[1]))
    h = mask.height
    g = np.zeros((h, mask.width, 4), np.uint8)
    for y in range(h):
        t = y / max(h - 1, 1)
        g[y, :, :3] = [int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)]
    g[:, :, 3] = np.array(mask)
    return Image.fromarray(g), bb


THEMES = {
    # dark = for light pages; light = for dark pages (same naming as the xMESH assets)
    "dark": {"top": (92, 96, 106), "bottom": (22, 23, 27), "glow": None},
    "light": {"top": (255, 255, 255), "bottom": (196, 200, 210), "glow": (150, 156, 172, 150)},
}


def lockup(chrome, theme, W=2400, H=600, S=2):
    th = THEMES[theme]
    W2, H2 = W * S, H * S
    canvas = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    f_reg = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 190 * S)
    f_bold = ImageFont.truetype(str(FONTS / "Inter-Bold.ttf"), 206 * S)
    f_sub = ImageFont.truetype(str(FONTS / "Inter-Medium.ttf"), 84 * S)
    big = (W2, 300 * S)
    t1, b1 = grad_text(big, "Singularity", f_reg, th["top"], th["bottom"], -2 * S)
    t2, b2 = grad_text(big, "MARC", f_bold, th["top"], th["bottom"], 4 * S)
    t3, b3 = grad_text(big, "0.8B", f_sub, th["top"], th["bottom"], 2 * S)
    cap = b2[3] - b2[1]  # cap height of MARC in px
    mk = int(cap * 1.55)
    m = chrome.resize((mk, mk), Image.LANCZOS)
    gap = int(44 * S)
    total = t1.width + gap + mk + gap + t2.width + 14 * S + t3.width
    x = (W2 - total) // 2
    base = H2 // 2 + cap // 2  # baseline so caps are centred
    layers = []
    layers.append((t1, x, base - b2[3]))
    x += t1.width + gap
    layers.append((m, x, H2 // 2 - mk // 2))
    x += mk + gap
    layers.append((t2, x, base - b2[3]))
    x += t2.width + 14 * S
    layers.append((t3, x, base - b3[3]))
    text_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    for im, lx, ly in layers:
        if im is m:
            continue
        text_layer.alpha_composite(im, (int(lx), int(ly)))
    if th["glow"]:
        a = text_layer.split()[3].filter(ImageFilter.GaussianBlur(10 * S))
        glow = Image.new("RGBA", (W2, H2), th["glow"][:3] + (0,))
        glow.putalpha(a.point(lambda v: int(v * th["glow"][3] / 255)))
        canvas.alpha_composite(glow)
    canvas.alpha_composite(text_layer)
    canvas.alpha_composite(m, (int(layers[1][1]), int(layers[1][2])))
    canvas = canvas.crop(canvas.getbbox())
    # re-centre on the fixed W x H canvas
    fin = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    fin.alpha_composite(canvas, ((W2 - canvas.width) // 2, (H2 - canvas.height) // 2))
    return fin.resize((W, H), Image.LANCZOS)


def founder_pieces(erode=0.0, r=10.0):
    """Founder's traced SVG (1254 box, shape ~258..992) -> smoothed polygons in a 256 box."""
    import re
    txt = (HERE / "mark-founder-white.svg").read_text()
    res = []
    for d in re.findall(r'd="([^"]+)"', txt):
        pts = [tuple(map(float, m)) for m in re.findall(r"([\d.]+) ([\d.]+)", d)]
        pts = [((x - 258) * 256 / 734, (y - 270) * 256 / 715) for x, y in pts]
        g = Polygon(pts).buffer(0).simplify(0.6)
        g = g.buffer(-(erode + r), join_style=2).buffer(r, join_style=1, quad_segs=24)
        res.append(g)
    return res


def main():
    chrome = clean_chrome()
    flat = founder_pieces(0.0, 4.0)
    small = founder_pieces(5.5, 6.0)
    write_svg("mark-flat-black.svg", flat, "#0c0c0e")
    write_svg("mark-flat-white.svg", flat, "#f2f2f3")
    write_svg("mark-small.svg", small, "#0c0c0e")
    raster(flat, 1024, (12, 12, 14, 255)).save(OUT / "mark-flat-black.png")
    raster(flat, 1024, (242, 242, 243, 255)).save(OUT / "mark-flat-white.png")
    for px in (16, 32, 48, 180, 192, 512):
        raster(small if px <= 48 else flat, px, (242, 242, 243, 255), (12, 12, 14, 255), 0.78).save(OUT / f"icon-{px}.png")
    raster(small, 64, (242, 242, 243, 255), (12, 12, 14, 255), 0.78).save(
        OUT / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)]
    )
    for th in THEMES:
        lockup(chrome, th).save(OUT / f"marc-wordmark-{th}.png")
    # banner
    bn = Image.new("RGBA", (1500, 500), (10, 10, 12, 255))
    wm = Image.open(OUT / "marc-wordmark-light.png").resize((1300, 325), Image.LANCZOS)
    bn.alpha_composite(wm, (100, 50))
    d = ImageDraw.Draw(bn)
    f = ImageFont.truetype(str(FONTS / "Inter-Medium.ttf"), 30)
    s = "Multi-protocol Agentic Reasoning & Commerce"
    d.text(((1500 - d.textlength(s, font=f)) / 2, 382), s, font=f, fill=(150, 153, 162, 255))
    bn.convert("RGB").save(OUT / "marc-banner.png")


if __name__ == "__main__":
    main()
