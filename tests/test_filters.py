"""Smoke tests for all eleven filters and the dynamic galaxy background."""

import numpy as np

from filters import FILTER_NAMES, apply_filter, generate_galaxy_background


def test_all_filters_preserve_roi_shape_and_type():
    roi = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
    for name in FILTER_NAMES:
        out = apply_filter(roi, name)
        assert out is not None
        assert out.shape == roi.shape
        assert out.dtype == np.uint8


def test_galaxy_uses_requested_size():
    background = generate_galaxy_background(640, 360)
    assert background.shape == (360, 640, 3)
    assert tuple(background[0, 0]) == (30, 10, 40)


def test_galaxy_filter_replaces_background_only():
    frame = np.full((60, 80, 3), 200, dtype=np.uint8)
    mask = np.ones((60, 80), dtype=np.uint8)
    mask[:, :40] = 0
    galaxy = np.zeros_like(frame)
    out = apply_filter(frame, "GALAXY", 0, 0, mask, galaxy)
    assert np.all(out[:, 40:] == 200)
    assert np.all(out[:, :40] == 0)


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
