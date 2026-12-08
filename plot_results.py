"""Plot the measured novel-view coverage and depth accuracy as a standalone figure."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


STYLE = {
    "freiburg1_room": ("Freiburg 1 Room", "#13665c", "o"),
    "freiburg2_desk": ("Freiburg 2 Desk", "#9c4b2f", "s"),
    "freiburg3_long_office_household": ("Freiburg 3 Office", "#385c8b", "^"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Figure path stem, without the extension")
    args = parser.parse_args(argv)
    results = json.loads(args.summary.read_text(encoding="utf-8"))["sequences"]
    figure, axes = plt.subplots(1, 2, figsize=(10.1, 4.1), layout="constrained")
    figure.set_facecolor("#f9fbfd")
    for ax, key, title in zip(axes, ("coverage", "depth_inlier_fraction"),
                              ("Newly visible pixels rendered", "Newly visible pixels with accurate depth")):
        for sequence, (label, color, marker) in STYLE.items():
            buckets = results[sequence]["by_displacement"]
            x = [float(distance) * 100 for distance in buckets]
            y = [values["disoccluded"][key] for values in buckets.values()]
            ax.plot(x, y, color=color, marker=marker, linewidth=2.1, markersize=6.5, label=label)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#17273e", pad=10)
        ax.set_xlabel("Camera translation (cm)")
        ax.set_xticks([3.5, 7.0, 11.5])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.04)
        ax.grid(axis="y", color="#d8e3ec", linewidth=0.8)
        ax.set_axisbelow(True)
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(False)
    axes[1].legend(loc="upper right", frameon=False)
    figure.suptitle("Single-image reconstruction at real held-out camera poses",
                   x=.03, ha="left", fontsize=15, fontweight="bold", color="#17273e")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".png"), dpi=180)
    figure.savefig(args.output.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    main()
