import numpy as np
import pytest
import torch

from utils.MolNexTR.dataset import get_transforms
from utils.MolNexTR.image_pose import ImageAtomPose, project_atoms, transform_with_pose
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



def test_pose_offset_uses_horizontal_and_vertical_cell_sizes():
    pose = ImageAtomPose(8, 4, refine=True)
    atoms = torch.randn(2, 8)
    image = torch.randn(4, 6, 4)
    with torch.no_grad():
        centers = pose(atoms, image, unique=True)
        pose.offset[-1].bias.copy_(torch.tensor([0.4, -0.7]))
        refined = pose(atoms, image, unique=True)
        expected = torch.tensor([0.4, -0.7]).tanh() * 0.5 / torch.tensor([6., 4.])
        torch.testing.assert_close(refined - centers, expected.expand_as(centers))



def test_fine_pose_grid_combines_native_swin_stages():
    pose = ImageAtomPose(8, 4, fine_width=2)
    coarse = torch.ones(1, 4, 6, 4)
    fine = torch.randn(1, 8, 12, 2)

    initial = pose.image_features(coarse, fine)
    assert initial.shape == (1, 8, 12, 4)
    torch.testing.assert_close(initial, torch.ones_like(initial))
    initial.square().mean().backward()
    assert torch.count_nonzero(pose.fine_projection.weight.grad)



def test_coarse_assignment_selects_a_child_in_each_unique_parent():
    pose = ImageAtomPose(8, 4, fine_width=2, coarse_first=True)
    logits = torch.full((2, 24), -8.0)
    logits[:, [0, 1, 6, 7]] = 4
    logits[:, 8] = 5
    logits[:, [16, 17, 22, 23]] = 3.8
    coarse = pose.child_logits(logits, 4, 6)

    assert coarse.shape == (2, 6, 4)
    assert pose.select_grid_cells(logits, 4, 6).tolist() == [0, 0]
    selected = pose.select_grid_cells(logits, 4, 6, unique=True)
    assert set(selected.tolist()) == {0, 16}
