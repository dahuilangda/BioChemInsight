import numpy as np
import pytest
import torch

from utils.MolNexTR.dataset import get_transforms
from utils.MolNexTR.image_pose import project_atoms, transform_with_pose
from utils.MolNexTR.model import resize_small_image_to_long_edge


@pytest.mark.parametrize('shape,blank', [((73, 152), False), ((321, 497), False), ((63, 91), True)])
def test_round_trip_to_recognizer_input(shape, blank):
    height, width = shape
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    if not blank:
        image[11:45, 35:92] = 0
    resized = resize_small_image_to_long_edge(image, 384)
    transform = get_transforms(384, 384, augment=False)
    result, pose = transform_with_pose(transform, resized, shape)
    original = np.array([[0, 0], [width - 1, height - 1], [width * 0.3, height * 0.7]])
    resized_height, resized_width = resized.shape[:2]
    keypoints = (original + 0.5) * [resized_width / width, resized_height / height] - 0.5
    direct = transform(image=resized, keypoints=keypoints.tolist())
    assert torch.equal(direct['image'], result['image'])
    assert (pose['height'], pose['width']) == shape
    atoms = project_atoms(pose, np.asarray(direct['keypoints']) / 384)
    np.testing.assert_allclose([[atom['x'], atom['y']] for atom in atoms], original, atol=1e-4)
