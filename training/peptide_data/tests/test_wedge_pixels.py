import numpy as np
from PIL import Image, ImageDraw

from training.peptide_data.wedge_pixels import wedge_class


def test_wedge_pixels_recognize_taper_and_direction():
    image = Image.new("L", (128, 48))
    draw = ImageDraw.Draw(image)
    start, end = np.array([10, 24]), np.array([110, 24])
    draw.polygon([(10, 24), (110, 14), (110, 34)], fill=255)
    ink = np.asarray(image, dtype=np.float32) / 255
    assert wedge_class(ink, start, end) == 5
    assert wedge_class(ink, end, start) == 7
    for x in range(12, 110, 8):
        draw.rectangle((x, 0, x + 4, 47), fill=0)
    ink = np.asarray(image, dtype=np.float32) / 255
    assert wedge_class(ink, start, end) == 6
    assert wedge_class(ink, end, start) == 8
    draw.rectangle((0, 0, 127, 47), fill=0)
    draw.line([tuple(start), tuple(end)], fill=255, width=3)
    assert wedge_class(np.asarray(image, dtype=np.float32) / 255, start, end) == 0


def test_pixel_wedge_does_not_replace_a_predicted_apex(monkeypatch):
    import torch

    from training.peptide_data import wedge_pixels

    bonds = torch.zeros((1, 4, 4, 9))
    for index in (1, 2, 3):
        bonds[0, 0, index, 1] = bonds[0, index, 0, 1] = 2
    bonds[0, 0, 3, 5] = bonds[0, 3, 0, 7] = 3
    elements = torch.zeros((1, 4, 7))
    elements[0, :, 6] = 1
    monkeypatch.setattr(wedge_pixels, "wedge_class", lambda *_: 5)
    result = wedge_pixels.apply_wedge_pixels(
        np.ones((20, 20)),
        np.zeros((4, 2)),
        {"joint_bonds": bonds, "elements": elements},
    )
    assert torch.equal(result["joint_bonds"], bonds)
