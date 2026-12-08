"""Check that completion fills a novel-view gap in 3D without covering the source."""

import unittest

import numpy as np

from complete_background import complete_scene
from geometry import Camera, triangulate
from render import cropped, render
from texture_prior import SHAPES, TexturePrior


class CompletionTest(unittest.TestCase):
    def test_textured_patch_only_appears_when_background_is_exposed(self):
        height, width = 72, 96
        camera = Camera(130, 130, 47.5, 35.5)
        depth = np.full((height, width), 3, dtype=np.float32)
        depth[:, 41:62] = 1
        background = np.array([48, 120, 200], dtype=np.uint8)
        rgb = np.broadcast_to(background, (height, width, 3)).copy()
        rgb[:, 41:62] = (216, 72, 66)
        front = triangulate(depth, rgb, camera, .055, close_cuts=True)
        empty = triangulate(np.full_like(depth, np.inf), rgb, camera, .055)
        original = (front, empty)

        def inpaint(image, hole):
            return np.where(hole[..., None], background, image)

        repaired = complete_scene(original, camera, (width, height), .10, inpaint)
        baseline_rgb, _, labels = render(original, camera, (width, height))
        completed_rgb, _, completed_labels = render(repaired, camera, (width, height))
        np.testing.assert_array_equal(completed_rgb[labels > 0], baseline_rgb[labels > 0])
        self.assertFalse((completed_labels >= 3).any())
        for offset in (-.07, .07):
            _, _, before = render(original, camera, (width, height), (offset, 0, 0))
            colors, _, after = render(repaired, camera, (width, height), (offset, 0, 0))
            self.assertGreater(np.count_nonzero(cropped(before) == 0), 100)
            self.assertEqual(np.count_nonzero(cropped(after) == 0), 0)
            patch_pixels = cropped(colors)[cropped(after) >= 3]
            self.assertGreater(len(patch_pixels), 100)
            self.assertTrue((patch_pixels == background).all())

    def test_trained_texture_only_changes_supported_masked_texels(self):
        original = np.full((14, 18, 3), 85, dtype=np.uint8)
        missing = np.zeros(original.shape[:2], dtype=bool)
        missing[4:10, 4:12] = True
        supported = np.zeros_like(missing)
        supported[5:8, 6:10] = True
        weights = [np.zeros(shape, dtype=np.float32) for shape in SHAPES]
        weights[-1][:] = .08
        model = TexturePrior(np.zeros(12, np.float32), np.ones(12, np.float32), weights)
        adjusted = model(original, original, missing, supported)
        self.assertTrue((adjusted[supported] == 105).all())
        np.testing.assert_array_equal(adjusted[~supported], original[~supported])


if __name__ == "__main__":
    unittest.main()
