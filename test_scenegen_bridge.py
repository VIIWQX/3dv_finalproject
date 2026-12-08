"""Regression coverage for registration, safe replacement, and GLB camera round-trip."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from geometry import Camera, Layer
from render import write_glb
from scenegen_bridge import glb_camera, match_texture, merge, prepare, render_projection, write_json


class SceneGenBridgeTest(unittest.TestCase):
    def test_texture_gain_preserves_alpha_and_limits_extreme_ratios(self):
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGBA", (4, 4), (100, 100, 100, 192)))
        rgb = np.full((22, 22, 3), 100, dtype=np.uint8)
        source = np.zeros_like(rgb) + np.array([70, 130, 153], dtype=np.uint8)
        gains = match_texture(material, rgb, source, np.ones(rgb.shape[:2], dtype=bool))
        self.assertEqual(gains, [0.7, 1.3, 1.5])
        self.assertEqual(material.baseColorTexture.getpixel((0, 0)), (70, 130, 150, 192))

    def test_fuses_consistent_meshes_and_preserves_base_when_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shape = (158, 208)
            camera = Camera(190, 186, 99.7, 76.4)
            y, x = np.indices(shape)
            photo = np.stack((x, y, np.full(shape, 140)), axis=-1).astype(np.uint8)
            Image.fromarray(photo).save(root / "photo.png")
            (root / "masks").mkdir()
            calibration = np.eye(4)
            calibration[:3, :3] = 1.35 * Rotation.from_euler("xyz", [17, 92, -25], degrees=True).as_matrix()
            calibration[:3, 3] = [0.22, -0.09, 1.8]
            norm_scene = trimesh.Scene()
            nodes = {}
            depth = np.full(shape, 5., dtype=np.float32)
            fixtures = [("box", (0.34, 0.41, 0.15), (-0.43, -0.25, 2.0)),
                        ("tall", (0.2, 0.5, 0.22), (-0.19, 0.32, 2.6)),
                        ("wide", (0.54, 0.19, 0.35), (0.42, 0.07, 2.3))]
            for label, extent, center in fixtures:
                mesh = trimesh.creation.box(extent)
                mesh.apply_translation(center)
                _, image_depth = render_projection(mesh.vertices, mesh.faces, camera, shape)
                mask = np.isfinite(image_depth)
                depth[mask] = image_depth[mask]
                Image.fromarray(mask.astype(np.uint8) * 255).save(root / "masks" / (label + ".png"))
                node = "model_" + label
                nodes[label] = node
                mesh.visual.face_colors = [225, 118, 82, 255]
                norm_scene.add_geometry(mesh, node_name=node, transform=np.linalg.inv(calibration))
            norm_scene.export(root / "foreground.glb")
            photo_manifest = prepare(root / "photo.png", root / "masks", root / "prepared", "fixture")
            generation = root / "generation.json"
            write_json(generation, {"generator": "synthetic regression fixture", "glb": "foreground.glb",
                                    "input_sha256": sha256(photo_manifest.read_bytes()).hexdigest(), "nodes": nodes})

            uv = np.column_stack((x.ravel(), y.ravel()))
            grid = np.arange(depth.size).reshape(shape)
            a, b, c, d = (pixels.ravel() for pixels in (grid[:-1, :-1], grid[:-1, 1:],
                                                       grid[1:, :-1], grid[1:, 1:]))
            faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((c, b, d))))
            flat_depth = depth.ravel()
            rays = np.column_stack(((uv[:, 0] - camera.cx) / camera.fx,
                                    (uv[:, 1] - camera.cy) / camera.fy, np.ones(len(uv))))
            visible = Layer(rays * flat_depth[:, None], faces, uv, photo)
            background = Layer(rays * 5.2, faces, uv, photo)
            base = root / "base.glb"
            write_glb(base, [visible, background], camera)
            np.save(root / "depth.npy", depth)
            result = merge(photo_manifest, generation, base, root / "depth.npy", root / "merged", viewer=True)
            self.assertEqual(result["accepted_objects"], 3, result["objects"])
            self.assertGreater(result["removed_visible_faces"], 100)
            fused = root / "merged" / "scene.glb"
            self.assertTrue((root / "merged" / "viewer.html").exists())
            self.assertEqual(glb_camera(base), glb_camera(fused))
            loaded = trimesh.load_scene(fused, process=False)
            self.assertEqual(set(loaded.graph.nodes_geometry),
                             {"Visible surfaces", "Estimated hidden background", "SceneGen box",
                              "SceneGen tall", "SceneGen wide"})
            self.assertEqual(len(loaded.geometry["Estimated hidden background"].faces), len(faces))
            unaligned = np.eye(4)
            unaligned[:3, 3] = [5, 5, 3]
            with patch("scenegen_bridge.fit_scene", return_value=(unaligned, 100.)):
                rejected = merge(photo_manifest, generation, base, root / "depth.npy", root / "rejected")
            self.assertEqual(rejected["accepted_objects"], 0)
            self.assertEqual((root / "rejected" / "scene.glb").read_bytes(), base.read_bytes())


if __name__ == "__main__":
    unittest.main()
