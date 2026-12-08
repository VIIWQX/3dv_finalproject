"""Ray-trace known hidden walls to measure the geometry module in isolation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from geometry import Camera
from reconstruct import build_scene
from render import cropped, render


SIZE = (128, 96)
CAMERA = Camera(148.0, 150.0, 63.5, 47.5)


def raytrace(wall, card, shift, rgb_front):
    height, width = SIZE[1], SIZE[0]
    y, x = np.indices((height, width), dtype=np.float32)
    u, v = (x - CAMERA.cx) / CAMERA.fx, (y - CAMERA.cy) / CAMERA.fy
    ax, by, cz = wall
    ox, oy = shift
    wall_depth = (1 - ax * ox - by * oy) / (ax * u + by * v + cz)
    wx, wy = ox + wall_depth * u, oy + wall_depth * v
    zfront, left, right, top, bottom = card
    front = ((u * zfront + ox >= left) & (u * zfront + ox <= right)
             & (v * zfront + oy >= top) & (v * zfront + oy <= bottom))
    color = np.stack((81 + 22 * np.sin(wx * 4.1), 130 + 27 * np.cos(wy * 3.2),
                      187 + 20 * np.sin((wx - wy) * 2.8)), axis=2).astype(np.uint8)
    color[front] = rgb_front
    depth = np.where(front, zfront, wall_depth).astype(np.float32)

    # Is the same background point behind the card in the original camera?
    scale = zfront / wall_depth
    sx, sy = wx * scale, wy * scale
    hidden = (~front & (sx >= left) & (sx <= right) & (sy >= top) & (sy <= bottom))
    return color, depth, hidden


def sample_case(rng, trial):
    zfront = float(rng.uniform(.9, 1.55))
    x0, x1 = rng.uniform(28, 42), rng.uniform(81, 100)
    y0, y1 = rng.uniform(16, 28), rng.uniform(67, 78)
    card = (zfront, (x0 - CAMERA.cx) * zfront / CAMERA.fx, (x1 - CAMERA.cx) * zfront / CAMERA.fx,
            (y0 - CAMERA.cy) * zfront / CAMERA.fy, (y1 - CAMERA.cy) * zfront / CAMERA.fy)
    wall = (float(rng.uniform(-.13, .13)), float(rng.uniform(-.12, .12)), 1 / float(rng.uniform(2.1, 4.2)))
    rgb_front = (207, 102, 56) if trial % 2 == 0 else (117, 133, 164)
    rgb, truth, _ = raytrace(wall, card, (0, 0), rgb_front)
    blur = float(rng.uniform(.95, 1.65))
    bias = rng.uniform(-.012, .012)
    noisy = gaussian_filter(1 / truth, blur) * (1 + bias + .004 * rng.normal(size=truth.shape))
    estimate = (1 / noisy).astype(np.float32)
    return rgb, estimate, wall, card, rgb_front


def measure(rendered_rgb, rendered_depth, labels, rgb, depth, hidden):
    rendered_rgb, rendered_depth, labels, rgb, depth, hidden = map(
        cropped, (rendered_rgb, rendered_depth, labels, rgb, depth, hidden)
    )
    found = hidden & (labels > 0)
    error = abs(depth[found] - rendered_depth[found])
    accurate = error < np.maximum(.075, .06 * depth[found])
    rear = labels[found] == 2
    color_error = (rgb[found].astype(np.float32) - rendered_rgb[found].astype(np.float32)) / 255
    return np.array([hidden.sum(), found.sum(), accurate.sum(), rear.sum(), (accurate & rear).sum(),
                     np.square(color_error).sum()], dtype=np.float64)


def run(count, seed):
    rng = np.random.default_rng(seed)
    scores = {}
    for trial in range(count):
        rgb, estimate, wall, card, rgb_front = sample_case(rng, trial)
        geometry = {method: build_scene(rgb, estimate, CAMERA, geometry=method) for method in ("strip", "planar")}
        theta = rng.uniform(0, 2 * np.pi)
        for length in (.07, .115):
            shift = (length * np.cos(theta), length * np.sin(theta))
            target_rgb, depth, hidden = raytrace(wall, card, shift, rgb_front)
            for method, layers in geometry.items():
                predicted = render(layers, CAMERA, SIZE, translation=(*shift, 0))
                totals = scores.setdefault((method, length), np.zeros(6, dtype=np.float64))
                totals += measure(*predicted, target_rgb, depth, hidden)
    results = {"synthetic_scenes": count, "seed": seed, "methods": {}}
    for (method, length), (pixels, covered, accurate, rear, rear_accurate, squared) in scores.items():
        row = {"known_hidden_pixels": int(pixels), "coverage": covered / pixels if pixels else None,
               "depth_inlier_fraction": accurate / pixels if pixels else None,
               "rear_fraction": rear / pixels if pixels else None,
               "rear_depth_inlier_fraction": rear_accurate / rear if rear else None,
               "rgb_psnr_db_on_covered": float(-10 * np.log10(squared / (covered * 3))) if covered and squared else None}
        results["methods"].setdefault(method, {})[f"{length:.3f}"] = row
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    results = json.dumps(run(args.scenes, args.seed), indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(results, encoding="utf-8")
    print(results, end="", flush=True)


if __name__ == "__main__":
    main()
