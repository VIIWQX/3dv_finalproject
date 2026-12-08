"""Illustrate RGB-guided depth alignment and occlusion completion on a known plane."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from geometry import triangulate
from geometry_v2 import planar_background, snap_depth_edges
from reconstruct import EDGE_LOG
from render import render
from synthetic_validation import CAMERA, SIZE, raytrace


def figure(output):
    wall = (.10, .09, .37)
    z, left, right, top, bottom = 1.15, 35, 91, 21.25, 74.75
    card = (z, (left - CAMERA.cx) * z / CAMERA.fx, (right - CAMERA.cx) * z / CAMERA.fx,
            (top - CAMERA.cy) * z / CAMERA.fy, (bottom - CAMERA.cy) * z / CAMERA.fy)
    color = (207, 102, 56)
    rgb, known, _ = raytrace(wall, card, (0, 0), color)
    blurred = gaussian_filter(1 / known, 1.4)
    aligned = snap_depth_edges(1 / blurred, rgb)
    rear, texture = planar_background(aligned, rgb, CAMERA, EDGE_LOG, .115, 22)
    layers = (triangulate(aligned, rgb, CAMERA, EDGE_LOG, close_cuts=True),
              triangulate(rear, texture, CAMERA, EDGE_LOG))
    shift, y = -.115, int(CAMERA.cy)
    rendered, _, mask = render(layers, CAMERA, SIZE, translation=(shift, 0, 0))
    _, _, newly_visible = raytrace(wall, card, (shift, 0), color)

    ink, edge, estimated = "#17273e", "#9c4b2f", "#13665c"
    plot, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), layout="constrained")
    plot.set_facecolor("#f9fbfd")
    plot.suptitle("RGB-guided depth edges and local background completion", x=.02,
                  ha="left", color=ink, fontweight="bold", fontsize=15)
    for axis, title in zip(axes, ("Align the depth cut", "Extend the far surface", "Render the new viewpoint")):
        axis.set_title(title, loc="left", color=ink, fontweight="bold", fontsize=11, pad=9)

    x = np.arange(left - 8, left + 14)
    first, second, third = axes
    first.step(x, 1 / known[y, x], where="mid", color=ink, ls=":", lw=2, label="Known depth")
    first.plot(x, blurred[y, x], color="#69768a", lw=1.7, label="Blurred depth")
    first.step(x, 1 / aligned[y, x], where="mid", color=estimated, lw=2, label="After alignment")
    first.axvline(left - .5, color=edge, lw=1.4, alpha=.8)
    first.set_ylabel("Inverse depth (1/m)")
    first.legend(loc="lower right", fontsize=8, frameon=False)

    wall_inverse = wall[0] * (x - CAMERA.cx) / CAMERA.fx + wall[1] * (y - CAMERA.cy) / CAMERA.fy + wall[2]
    valid = (x >= left) & np.isfinite(rear[y, x])
    second.axvspan(left - .5, x[-1], color="#e9f3f1", lw=0)
    second.plot(x, wall_inverse, color=ink, ls=":", lw=2, label="Known wall")
    second.scatter(x[x < left], 1 / aligned[y, x[x < left]], s=24, color="#69768a", label="Far-side samples")
    second.plot(x[valid], 1 / rear[y, x[valid]], "o-", color=estimated, lw=2, markersize=4, label="Predicted behind edge")
    second.set_ylabel("Wall inverse depth (1/m)")
    second.legend(loc="lower right", fontsize=8, frameon=False)

    for axis in (first, second):
        axis.set_xlim(x[0], x[-1])
        axis.set_xlabel("Source image column (px)")
        axis.grid(axis="y", color="#d8e3ec", linewidth=.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    third.imshow(rendered)
    third.contour(newly_visible, levels=[.5], colors=["white"], linewidths=1.0, linestyles="dashed")
    third.contour(newly_visible & (mask == 2), levels=[.5], colors=["#84f5db"], linewidths=1.25)
    third.set_xlim(12, SIZE[0] - 10)
    third.set_ylim(SIZE[1] - 9, 8)
    third.set_xticks([])
    third.set_yticks([])
    third.set_xlabel("11.5 cm shift\nDashed  newly visible  ·  Mint  rear mesh", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot.savefig(output.with_suffix(".png"), dpi=180)
    plot.savefig(output.with_suffix(".pdf"))
    plt.close(plot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Figure path stem, without the extension")
    args = parser.parse_args(argv)
    figure(args.output)


if __name__ == "__main__":
    main()
