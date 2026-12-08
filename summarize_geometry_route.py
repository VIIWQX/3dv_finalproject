"""Summarize matched TUM benchmarks with paired time-block intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_tum import aggregate


METHODS = ("da2_planar", "moge_planar", "moge_normal_planar")


def read_run(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if len(summary["sequences"]) != 1:
        raise ValueError("Expected one sequence per run directory")
    name, metrics = next(iter(summary["sequences"].items()))
    cases = [json.loads(file.read_text(encoding="utf-8")) for file in sorted((folder / name / "cases").glob("*.json"))]
    if len(cases) != metrics["methods"][METHODS[0]]["sources"] or len({row["source"] for row in cases}) != len(cases):
        raise ValueError(f"Missing or duplicate source cases in {folder}")
    return name, metrics, cases, (summary["tokens"], summary["moge_metric_scale"])


def paired_intervals(sequences):
    rng = np.random.default_rng(20261208)
    trials = 2000
    bootstrap = np.zeros((trials, len(METHODS), 3), dtype=np.int64)
    used = {}
    for sequence, cases in sequences.items():
        times = [float(Path(case["source"]).stem) for case in cases]
        origin = min(times)
        bins = {}
        for case, time in zip(cases, times):
            views = [[view for view in case["methods"][name]["views"] if view["goal_m"] == .07] for name in METHODS]
            if not views[0]:
                continue
            if any(len(items) != 1 or items[0]["target"] != views[0][0]["target"] for items in views):
                raise ValueError("Paired methods do not use the same target view")
            totals = bins.setdefault(int((time - origin) / 10), np.zeros((len(METHODS), 3), dtype=np.int64))
            for method, items in enumerate(views):
                hidden = items[0]["disoccluded"]
                totals[method] += [hidden["pixels"], hidden["covered"], hidden["depth_inliers"]]
        blocks = np.stack(list(bins.values()))
        if not (blocks[:, :, 0] == blocks[:, :1, 0]).all():
            raise ValueError("Paired methods use different newly visible masks")
        draws = rng.integers(len(blocks), size=(trials, len(blocks)))
        bootstrap += blocks[draws].sum(axis=1)
        used[sequence] = len(blocks)
    bootstrap = bootstrap[bootstrap[:, 0, 0] > 0]
    fractions = bootstrap[..., 1:] / bootstrap[..., :1]
    comparisons = {}
    for key, before, after in (("moge_normal_vs_da2", 0, 2), ("normal_vs_moge_planar", 1, 2)):
        delta = fractions[:, after] - fractions[:, before]
        bounds = np.quantile(delta, [.025, .975], axis=0).T.tolist()
        comparisons[key] = {"coverage_delta_95pct_interval": bounds[0], "depth_hit_delta_95pct_interval": bounds[1]}
    return {"baseline_m": .07, "ten_second_blocks": used, "comparisons": comparisons}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = [read_run(folder) for folder in args.runs]
    if len({settings for _, _, _, settings in runs}) != 1 or len({name for name, _, _, _ in runs}) != len(runs):
        parser.error("Use distinct sequences scored at a common MoGe token count and scale")
    tokens, scale = runs[0][-1]
    cases = {name: rows for name, _, rows, _ in runs}
    combined = {method: aggregate([item["methods"][method] for items in cases.values() for item in items])
                for method in METHODS}
    report = {"moge_tokens": tokens, "moge_metric_scale": scale, "sources": sum(map(len, cases.values())),
              "pair_count": combined[METHODS[0]]["views"], "sequences": {name: metrics for name, metrics, _, _ in runs},
              "combined": combined, "paired_intervals": paired_intervals(cases)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for method, row in combined.items():
        target = row["by_displacement"]["0.070"]["disoccluded"]
        print(method, row["source_depth"]["abs_rel"], target["coverage"], target["depth_inlier_fraction"])


if __name__ == "__main__":
    main()
