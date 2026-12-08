"""Regression checks with a known two-plane scene and a translated camera."""

import json
from pathlib import Path
from struct import unpack_from
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from geometry import Camera, background_layer, triangulate
from render import render, write_glb


class LayeredSceneTest(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 96, 128
        self.camera = Camera(140, 140, 63.5, 47.5)
        self.blue = (17, 84, 173)
        self.orange = (213, 103, 35)
        self.rgb = np.full((self.height, self.width, 3), self.blue, dtype=np.uint8)
        self.depth = np.full((self.height, self.width), 3.0, dtype=np.float32)
        self.rgb[:, 40:88] = self.orange
        self.depth[:, 40:88] = 1.0

    def layers(self):
        rear, texture = background_layer(self.depth, self.rgb, self.camera, 0.055, 0.07, 18)
        return [triangulate(self.depth, self.rgb, self.camera, 0.055, close_cuts=True),
                triangulate(rear, texture, self.camera, 0.055)]

    def test_background_at_a_known_disocclusion(self):
        layers = self.layers()
        self.assertGreater(len(layers[1].faces), 0)
        _, center_depth, center_layers = render(layers, self.camera, (self.width, self.height))
        self.assertEqual(center_layers[49, 81], 1)
        self.assertAlmostEqual(center_depth[49, 81], 1, places=5)
        image, depth, labels = render(layers, self.camera, (self.width, self.height), (0.07, 0, 0))
        # At +7 cm, the foreground's right edge moves ~9.8 px, the back wall ~3.3 px.
        # Pixel (82,49) now sees a section of the wall hidden in the input image.
        self.assertEqual(labels[49, 82], 2)
        self.assertAlmostEqual(depth[49, 82], 3, places=3)
        self.assertTupleEqual(tuple(image[49, 82]), self.blue)
        self.assertEqual(labels[49, 70], 1)

    def test_flat_plane_does_not_create_hidden_geometry(self):
        rear, _ = background_layer(np.full_like(self.depth, 2), self.rgb, self.camera, 0.055, 0.07, 18)
        self.assertFalse(np.isfinite(rear).any())

    def test_cut_has_no_source_view_crack(self):
        front, _ = self.layers()
        camera = self.camera.resized(2, 2)
        _, depth, mask = render([front], camera, (self.width * 2, self.height * 2))
        self.assertEqual(mask[100, 79:81].tolist(), [1, 1])
        np.testing.assert_allclose(depth[100, 79:81], [3, 1], atol=1e-5)

    def test_export_contains_two_textured_meshes(self):
        layers = self.layers()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.glb"
            write_glb(path, layers, self.camera)
            glb = trimesh.load_scene(path, process=False)
            encoded = path.read_bytes()
        json_length, = unpack_from("<I", encoded, 12)
        camera = json.loads(encoded[20:20 + json_length])["cameras"][0]
        self.assertAlmostEqual(camera["perspective"]["aspectRatio"], self.width / self.height)
        self.assertEqual(camera["extras"]["fx"], self.camera.fx)
        self.assertEqual(set(glb.geometry), {"Visible surfaces", "Estimated hidden background"})
        for label, layer in zip(("Visible surfaces", "Estimated hidden background"), layers):
            mesh = glb.geometry[label]
            self.assertEqual(len(mesh.faces), len(layer.faces))
            self.assertEqual(mesh.visual.material.baseColorTexture.size, (self.width, self.height))
            self.assertTrue(np.isfinite(mesh.vertices).all())
            np.testing.assert_allclose(mesh.vertices, layer.vertices * [1, -1, -1])


if __name__ == "__main__":
    unittest.main()
