"""Analytic checks for textured depth edges and sloped hidden geometry."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from geometry import Camera, triangulate
from geometry_v2 import planar_background, snap_depth_edges
from render import render


class PlanarCompletionTest(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 96, 128
        self.camera = Camera(140, 140, 63.5, 47.5)
        y, x = np.indices((self.height, self.width), dtype=np.float32)
        self.wall = 1 / (0.34 + 0.0010 * (x - self.width / 2) + 0.00065 * (y - self.height / 2))
        self.depth = self.wall.copy()
        self.depth[:, 40:87] = 1.0
        self.color = np.full((self.height, self.width, 3), (30, 100, 250), dtype=np.uint8)
        self.color[:, 40:87] = (255, 20, 10)

    def test_aligns_a_blurred_depth_cut_to_rgb(self):
        blurred = 1 / gaussian_filter(1 / self.depth, 1.4)
        aligned = snap_depth_edges(blurred, self.color)
        near_edge = np.s_[:, 37:44]
        before = np.mean(np.abs(blurred[near_edge] - self.depth[near_edge]))
        after = np.mean(np.abs(aligned[near_edge] - self.depth[near_edge]))
        self.assertLess(after, before * 0.30)
        np.testing.assert_array_equal(aligned[:, :35], blurred[:, :35])

    def test_does_not_align_a_color_only_seam(self):
        flat = np.full_like(self.depth, 2.0)
        np.testing.assert_array_equal(snap_depth_edges(flat, self.color), flat)

    def test_extrapolates_inverse_depth_of_the_sloped_wall(self):
        rear, texture = planar_background(self.depth, self.color, self.camera, .055, .115, 22)
        np.testing.assert_allclose(rear[48, 41:49], self.wall[48, 41:49], rtol=0.003)
        np.testing.assert_array_equal(texture[48, 45], [30, 100, 250])
        layered = (triangulate(self.depth, self.color, self.camera, .055, close_cuts=True),
                   triangulate(rear, texture, self.camera, .055))
        image, _, mask = render(layered, self.camera, (self.width, self.height), (.11, 0, 0))
        self.assertEqual(mask[48, 78], 2)
        np.testing.assert_array_equal(image[48, 78], [30, 100, 250])


if __name__ == "__main__":
    unittest.main()
