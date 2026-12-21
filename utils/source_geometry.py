from math import isfinite


def source_box(box, width, height):
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return None
    if not all(type(v) in (int, float) and isfinite(v) for v in (*box, width, height)):
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    return [left / width, top / height, right / width, bottom / height]


def measurement_box(box, region=(0, 0, 1, 1)):
    bounds = source_box(box, 1000, 1000)
    if not bounds:
        return {}
    x, y, width, height = region
    left, top, right, bottom = bounds
    return {"source_cell": {"box": [
        x + left * width, y + top * height,
        min(1, x + right * width), min(1, y + bottom * height),
    ]}}
