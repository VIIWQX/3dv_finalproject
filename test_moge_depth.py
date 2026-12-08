"""Synthetic checks for camera recovery and normal-guided extrapolation."""

import unittest

import numpy as np

from geometry import Camera
from geometry_v2 import planar_background
from moge_depth import fit_point_map
from reconstruct import build_scene
from render import render


class PointMapTest(unittest.TestCase):
    def test_recovers_camera_and_depth_shift_despite_outliers(self):
        height, width = 72, 96
        camera = Camera(118, 118, (width - 1) / 2, (height - 1) / 2)
        y, x = np.indices((height, width), dtype=np.float32)
        depth = 1.9 + 0.4 * x / width + 0.22 * np.sin(y / 8)
        points = np.stack(((x - camera.cx) * depth / camera.fx,
                           (y - camera.cy) * depth / camera.fy, depth - 0.72), axis=-1)
        points[10:25, 12:29, :2] += 0.8
        valid = np.ones(depth.shape, dtype=bool)
        valid[:8] = False
        estimated, shift = fit_point_map(points, valid, None)
        self.assertAlmostEqual(estimated.fx, camera.fx, delta=0.5)
        self.assertAlmostEqual(shift, 0.72, delta=0.015)
        known, shift = fit_point_map(points, valid, camera)
        self.assertEqual(known, camera)
        self.assertAlmostEqual(shift, 0.72, delta=0.012)

    def test_coherent_normals_regularize_a_noisy_far_plane(self):
        height, width = 74, 100
        camera = Camera(118, 118, 49.5, 36.5)
        y, x = np.indices((height, width), dtype=np.float32)
        normal = np.array([.14, .05, .34], dtype=np.float32)
        inverse = normal[0] * (x - camera.cx) / camera.fx + normal[1] * (y - camera.cy) / camera.fy + normal[2]
        wall = 1 / inverse
        depth = 1 / (inverse + .004 * np.sin((x - 36) * 0.67))
        depth[:, 39:65] = 1.0
        color = np.full((height, width, 3), (30, 100, 250), dtype=np.uint8)
        color[:, 39:65] = (255, 20, 10)
        normals = np.ones((height, width, 3), dtype=np.float32) * (normal / np.linalg.norm(normal))
        plain, _ = planar_background(depth, color, camera, .055, .115, 22)
        guided, _ = planar_background(depth, color, camera, .055, .115, 22, normals)
        strip = np.s_[37, 42:46]
        self.assertLess(np.mean(np.abs(guided[strip] - wall[strip])),
                        np.mean(np.abs(plain[strip] - wall[strip])))
        fallback, _ = planar_background(depth, color, camera, .055, .115, 22, np.zeros_like(normals))
        np.testing.assert_array_equal(fallback, plain)

    def test_invalid_pixels_do_not_become_mesh_surfaces(self):
        height, width = 50, 62
        camera = Camera(70, 70, 30.5, 24.5)
        rgb = np.full((height, width, 3), 145, dtype=np.uint8)
        depth = np.full((height, width), 2, dtype=np.float32)
        valid = np.ones(depth.shape, dtype=bool)
        valid[:, 26:34] = False
        meshes = build_scene(rgb, depth, camera, valid=valid)
        _, _, layers = render(meshes, camera, (width, height))
        self.assertEqual(layers[25, 30], 0)
        self.assertEqual(layers[25, 14], 1)


if __name__ == "__main__":
    unittest.main()
