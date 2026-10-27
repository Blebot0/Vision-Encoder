#!/usr/bin/env python3
"""Slide-ready methodology figure: frozen encoders -> FeatureMap -> three heads."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "figures" / "method.png"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")

BLACK = (0, 0, 0)
GRAY = (95, 99, 104)
MUTED = (154, 160, 166)
MAROON = (92, 22, 22)
WHITE = (255, 255, 255)
FILL = (248, 248, 248)
ICE = (252, 248, 248)

W, H = 2400, 980
M = 56


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def text_size(draw, s, f):
    b = draw.textbbox((0, 0), s, font=f)
    return b[2] - b[0], b[3] - b[1]


def draw_text(draw, xy, s, f, fill=BLACK, anchor="lt"):
    draw.text(xy, s, font=f, fill=fill, anchor=anchor)


def round_box(draw, xy, fill=FILL, outline=BLACK, width=2, r=14):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def arrow(draw, x0, y, x1, fill=BLACK):
    draw.line((x0, y, x1 - 16, y), fill=fill, width=4)
    draw.polygon([(x1, y), (x1 - 18, y - 8), (x1 - 18, y + 8)], fill=fill)


def mini_grid(draw, x, y, n, cell, gap=2, fill=MAROON):
    for i in range(n):
        for j in range(n):
            x0 = x + j * (cell + gap)
            y0 = y + i * (cell + gap)
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), outline=fill, width=1)


def main():
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    f_kicker = font(20)
    f_title = font(28, bold=True)
    f_body = font(20)
    f_small = font(18)
    f_tiny = font(16)

    y_head = 48
    y_box = 118
    y_bot = 900

    # column geometry
    x_in = M
    w_in = 280
    x_enc = 400
    w_enc = 620
    x_adp = 1100
    w_adp = 360
    x_map = 1540
    w_map = 340
    x_task = 1960
    w_task = W - M - x_task

    mid = (y_box + y_bot) / 2

    draw_text(d, (x_in, y_head), "INPUT", f_kicker, MUTED)
    draw_text(d, (x_enc, y_head), "FROZEN ENCODERS", f_kicker, MUTED)
    draw_text(d, (x_adp, y_head), "ADAPTER", f_kicker, MUTED)
    draw_text(d, (x_map, y_head), "SHARED MAP", f_kicker, MUTED)
    draw_text(d, (x_task, y_head), "TASKS", f_kicker, MUTED)

    # input
    round_box(d, (x_in, y_box + 210, x_in + w_in, y_box + 560), fill=FILL)
    px, py, ps = x_in + 58, y_box + 248, 164
    d.rectangle((px, py, px + ps, py + ps), fill=(230, 230, 230), outline=BLACK, width=2)
    d.polygon(
        [(px + 18, py + 118), (px + 62, py + 58), (px + 96, py + 92), (px + 146, py + 36), (px + 146, py + 118)],
        fill=(200, 200, 200),
    )
    d.ellipse((px + 28, py + 28, px + 52, py + 52), fill=(210, 210, 210))
    draw_text(d, (x_in + w_in / 2, y_box + 448), "224 RGB", f_title, BLACK, "mm")
    draw_text(d, (x_in + w_in / 2, y_box + 492), "shared target", f_small, GRAY, "mm")

    # encoders
    encoders = [
        ("CLIP", "ViT-B/16", "14x14 x 768", "up"),
        ("DINOv2", "ViT-B/14", "16x16 x 768", "same"),
        ("MAE", "ViT-B/16", "14x14 x 768", "up"),
        ("SD-VAE", "kl-f8", "28x28 x 4", "down"),
    ]
    eh = 168
    gap = 18
    total = 4 * eh + 3 * gap
    y0 = y_box + ((y_bot - y_box) - total) / 2
    for i, (name, spec, grid, _dir) in enumerate(encoders):
        y = y0 + i * (eh + gap)
        round_box(d, (x_enc, y, x_enc + w_enc, y + eh), fill=ICE, outline=MAROON, width=2)
        d.rounded_rectangle((x_enc + 18, y + 18, x_enc + 118, y + 52), radius=8, fill=MAROON)
        draw_text(d, (x_enc + 68, y + 35), "frozen", f_tiny, WHITE, "mm")
        draw_text(d, (x_enc + 136, y + 36), name, f_title, BLACK, "lm")
        draw_text(d, (x_enc + 136, y + 78), spec, f_body, GRAY, "lm")
        draw_text(d, (x_enc + 136, y + 112), grid, f_body, BLACK, "lm")
        # schematic native grid (relative density, not literal token count)
        n, cell, gap = [("CLIP", 6, 8, 3), ("DINOv2", 7, 7, 3), ("MAE", 6, 8, 3), ("SD-VAE", 10, 5, 2)][i][1:]
        gw = n * cell + (n - 1) * gap
        gx = x_enc + w_enc - 32 - gw
        gy = y + (eh - gw) / 2
        mini_grid(d, gx, gy, n, cell, gap=gap, fill=MAROON if name != "DINOv2" else BLACK)

    # adapter
    round_box(d, (x_adp, mid - 170, x_adp + w_adp, mid + 170), fill=FILL, outline=MAROON, width=3)
    draw_text(d, (x_adp + w_adp / 2, mid - 110), "linear", f_title, BLACK, "mm")
    draw_text(d, (x_adp + w_adp / 2, mid - 72), "C to 256", f_body, GRAY, "mm")
    draw_text(d, (x_adp + w_adp / 2, mid - 18), "bilinear", f_title, BLACK, "mm")
    draw_text(d, (x_adp + w_adp / 2, mid + 20), "H, W to 16x16", f_body, GRAY, "mm")
    draw_text(d, (x_adp + w_adp / 2, mid + 88), "trained", f_small, MAROON, "mm")
    draw_text(d, (x_adp + w_adp / 2, mid + 118), "encoder is not", f_small, GRAY, "mm")

    # feature map
    round_box(d, (x_map, mid - 170, x_map + w_map, mid + 170), fill=FILL, outline=BLACK, width=3)
    draw_text(d, (x_map + w_map / 2, mid - 118), "FeatureMap", f_title, BLACK, "mm")
    draw_text(d, (x_map + w_map / 2, mid - 72), "(B, 256, 16, 16)", f_body, GRAY, "mm")
    mini_grid(d, x_map + w_map / 2 - 52, mid - 40, 8, 10, gap=3, fill=BLACK)
    draw_text(d, (x_map + w_map / 2, mid + 92), "global vec", f_title, BLACK, "mm")
    draw_text(d, (x_map + w_map / 2, mid + 128), "L2, retrieval only", f_small, GRAY, "mm")

    # tasks
    tasks = [
        ("Reconstruct", "upsample 256 to 3", "L1 + 0.1 LPIPS"),
        ("Retrieve", "no decoder", "5-NN, R@5, probe"),
        ("Segment", "same trunk + 1x1", "CE + Dice"),
    ]
    th = 168
    tgap = 22
    ttotal = 3 * th + 2 * tgap
    ty0 = y_box + ((y_bot - y_box) - ttotal) / 2
    for i, (name, line, loss) in enumerate(tasks):
        y = ty0 + i * (th + tgap)
        round_box(d, (x_task, y, x_task + w_task, y + th), fill=FILL)
        d.rectangle((x_task, y, x_task + 10, y + th), fill=MAROON)
        draw_text(d, (x_task + 28, y + 36), name, f_title, BLACK, "lm")
        draw_text(d, (x_task + 28, y + 78), line, f_body, GRAY, "lm")
        draw_text(d, (x_task + 28, y + 114), loss, f_body, BLACK, "lm")

    # arrows
    arrow(d, x_in + w_in + 12, mid, x_enc - 16)
    arrow(d, x_enc + w_enc + 12, mid, x_adp - 16)
    arrow(d, x_adp + w_adp + 12, mid, x_map - 16)
    arrow(d, x_map + w_map + 12, mid, x_task - 16)

    # footer
    d.line((M, 928, W - M, 928), fill=MAROON, width=3)
    draw_text(
        d,
        (W / 2, 954),
        "Same head architecture. Separate weights. If two encoders differ, it is the frozen features.",
        f_small,
        GRAY,
        "mm",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT, "PNG", optimize=True)
    print(f"Wrote {OUT} {im.size}")


if __name__ == "__main__":
    main()
