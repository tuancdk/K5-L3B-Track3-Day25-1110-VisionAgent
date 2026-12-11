"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # convention_probe.json: mean IoU 0.6986 (cao nhất trong 6 giả thuyết)
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels") or INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError("Chưa điền INFERRED_SCALE / INFERRED_ORDER theo convention_probe.json")
    a, b, c, d = (float(v) for v in raw_box)
    x1, y1, x2, y2 = (a, b, c, d) if INFERRED_ORDER == "xyxy" else (b, a, d, c)

    if INFERRED_SCALE == "norm1000":
        fx = fy = 1.0
    elif INFERRED_SCALE == "relative01":
        fx = fy = 1000.0
    else:  # absolute_pixels: img_w / img_h là processed_image_wh do server trả về
        fx, fy = 1000.0 / float(img_w), 1000.0 / float(img_h)

    x1, x2 = sorted((x1 * fx, x2 * fx))
    y1, y2 = sorted((y1 * fy, y2 * fy))
    return [round(min(1000.0, max(0.0, v)), 1) for v in (x1, y1, x2, y2)]
