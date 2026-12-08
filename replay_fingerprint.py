"""Compare a replayed benchmark against stable hashes of its numerical results."""

import argparse
import hashlib
import json
from pathlib import Path

from assets import sha256
from summarize_results import SCENES, read_cases


def json_hash(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_summary(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    summary.pop("median_cpu_inference_seconds")
    return summary


def fingerprint(results, calibration):
    sequences = {}
    for name, _, _ in SCENES:
        folder = results / name
        summary = load_summary(folder)
        cases = read_cases(folder, summary)
        for case in cases:
            del case["inference_seconds"], case["demo"]
        sequences[name] = {"source_frames": summary["sources"], "camera_pairs": summary["views"],
                           "cases_sha256": json_hash(cases), "summary_sha256": json_hash(summary)}
    nyu = results / "nyu"
    nyu_summary = load_summary(nyu)
    profile = json.loads(calibration.read_text(encoding="utf-8"))
    return {"tum": sequences, "nyu": {"training_frames": profile["training_frames"],
                                      "test_frames": nyu_summary["frames"],
                                      "calibration_sha256": json_hash(profile),
                                      "cases_sha256": sha256(nyu / "cases.csv"),
                                      "summary_sha256": json_hash(nyu_summary)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("profiles/nyu_scale.json"))
    parser.add_argument("--compare", type=Path, help="Check against exported benchmark hashes")
    parser.add_argument("--output", type=Path, help="Save the hashes for a future replay")
    args = parser.parse_args(argv)
    record = fingerprint(args.results, args.calibration)
    if args.compare:
        expected = json.loads(args.compare.read_text(encoding="utf-8"))
        differences = [name for name, current in record["tum"].items() if current != expected["tum"].get(name)]
        if record["nyu"] != expected["nyu"]:
            differences.append("NYU Depth V2")
        if differences:
            parser.error(f"Results differ from the reference for {', '.join(differences)}")
        print(f"Benchmark hashes match {args.compare}")
    contents = json.dumps(record, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(contents, encoding="utf-8")
    if not args.compare:
        print(contents, end="")


if __name__ == "__main__":
    main()
