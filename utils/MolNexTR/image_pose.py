from collections.abc import Callable, Sequence

import numpy as np


def transform_with_pose(
    transform: Callable, image: np.ndarray, source_shape: tuple[int, int]
) -> tuple[dict, dict]:
    height, width = image.shape[:2]
    source_height, source_width = source_shape
    result = transform(image=image, keypoints=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    origin, horizontal, vertical = np.asarray(result['keypoints'], dtype=float)[:, :2]
    basis = np.column_stack((horizontal - origin, vertical - origin))
    inverse = np.diag([source_width / width, source_height / height]) @ np.linalg.inv(basis)
    model_height, model_width = result['image'].shape[-2:]
    offset = -inverse @ origin + (np.array([source_width / width, source_height / height]) - 1) / 2
    normalized_to_source = np.column_stack((inverse @ np.diag([model_width, model_height]), offset))
    return result, {
        'frame': 'recognizer_input_pixels',
        'width': source_width,
        'height': source_height,
        'normalized_to_pixels': normalized_to_source.tolist(),
    }


def project_atoms(pose: dict, coordinates: Sequence[Sequence[float]]) -> list[dict]:
    transform = np.asarray(pose['normalized_to_pixels'], dtype=float)
    points = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    pixels = points @ transform[:, :2].T + transform[:, 2]
    width, height = pose['width'], pose['height']
    return [
        {
            'atom_number': str(index),
            'x': float(x),
            'y': float(y),
            'in_bounds': bool(0 <= x < width and 0 <= y < height),
        }
        for index, (x, y) in enumerate(pixels)
    ]
