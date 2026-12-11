"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    px = [x1 * img_w / 1000.0, y1 * img_h / 1000.0, x2 * img_w / 1000.0, y2 * img_h / 1000.0]
    lim = (img_w, img_h, img_w, img_h)
    return [int(round(min(max(v, 0.0), m))) for v, m in zip(px, lim)]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy, text: str, fill, font) -> None:
    """Nhãn chữ trắng trên nền màu của box, đặt ngay trên góc trái box (hoặc bên trong nếu sát mép)."""
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    w, h = r - l, b - t
    pad = max(2, h // 4)
    x, y = xy
    y = y - h - 2 * pad if y - h - 2 * pad >= 0 else y
    draw.rectangle([x, y, x + w + 2 * pad, y + h + 2 * pad], fill=fill)
    draw.text((x + pad - l, y + pad - t), text, fill=(255, 255, 255), font=font)


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    width = max(3, round(min(w, h) / 200))
    font = _font(max(12, round(min(w, h) / 30)))

    for box, color, name in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], outline=color, width=width)
        _label(draw, (x1, y1), name, color, font)

    if caption:
        l, t, r, b = draw.textbbox((0, 0), caption, font=font)
        pad = max(3, (b - t) // 3)
        draw.rectangle([0, 0, r - l + 2 * pad, b - t + 2 * pad], fill=(0, 0, 0))
        draw.text((pad - l, pad - t), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
