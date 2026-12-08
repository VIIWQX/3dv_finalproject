"""Summarize complete per-sequence runs and independent held-out camera pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_tum import TARGET_BASELINES, aggregate


SCENES = (
    ("freiburg1_room", "Freiburg 1 Room", "独立验证"),
    ("freiburg2_desk", "Freiburg 2 Desk", "独立验证"),
    ("freiburg3_long_office_household", "Freiburg 3 Office", "开发序列全量"),
)


def read_cases(folder, summary):
    cases = [json.loads(file.read_text(encoding="utf-8")) for file in sorted((folder / "cases").glob("*.json"))]
    if len(cases) != summary["sources"] or len({c["source_index"] for c in cases}) != len(cases):
        raise ValueError(f"Source case count does not match {folder / 'summary.json'}")
    views = [(case["source_index"], view["target_index"]) for case in cases for view in case["views"]]
    if len(views) != summary["views"] or len(set(views)) != len(views) or any(i == j for i, j in views):
        raise ValueError(f"Invalid source–target camera pairs in {folder}")
    return cases


def bootstrap_disocclusion(cases_by_sequence):
    """Resample ten-second source time blocks independently within each sequence."""
    rng = np.random.default_rng(20261208)
    trials = 1500
    estimates = {}
    for goal in TARGET_BASELINES:
        sums = np.zeros((trials, 3), dtype=np.float64)
        block_counts = {}
        for sequence, cases in cases_by_sequence.items():
            times = np.array([float(Path(case["input"]).stem) for case in cases])
            origin = times.min()
            blocks = {}
            for case, time in zip(cases, times):
                block = int((time - origin) / 10)
                for view in case["views"]:
                    if view["goal_m"] != goal:
                        continue
                    info = view["disoccluded"]
                    values = blocks.setdefault(block, np.zeros(3, dtype=np.float64))
                    values += [info["pixels"], info["covered"], info["depth_inliers"]]
            if not blocks:
                continue
            group = np.stack(list(blocks.values()))
            ids = rng.integers(len(group), size=(trials, len(group)))
            sums += group[ids].sum(axis=1)
            block_counts[sequence] = len(group)
        available = sums[:, 0] > 0
        estimates[f"{goal:.3f}"] = {
            "coverage_95pct_interval": np.quantile(sums[available, 1] / sums[available, 0], [.025, .975]).tolist(),
            "depth_inlier_fraction_95pct_interval": np.quantile(sums[available, 2] / sums[available, 0], [.025, .975]).tolist(),
            "ten_second_blocks": block_counts,
        }
    return estimates


def pct(value):
    return f"{value:.1%}" if value is not None else "—"


def interval(bounds):
    return f"{pct(bounds[0])}–{pct(bounds[1])}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--markdown", type=Path, default=Path("RESULTS.md"))
    parser.add_argument("--calibration", type=Path, default=Path("profiles/nyu_scale.json"))
    parser.add_argument("--development", type=Path, default=Path("outputs/development/geometry_study.json"))
    args = parser.parse_args(argv)
    summaries = {name: json.loads((args.results / name / "summary.json").read_text()) for name, _, _ in SCENES}
    cases = {name: read_cases(args.results / name, summary) for name, summary in summaries.items()}
    nyu = json.loads((args.results / "nyu" / "summary.json").read_text())
    calibration = json.loads(args.calibration.read_text())
    if not nyu["official_split_ids_verified"] or nyu["frames"] != 654 or calibration["training_frames"] != 795:
        raise ValueError("NYU train and test sizes do not match the official split")
    if any(run["metric_scale"] != calibration["metric_scale"] or run["geometry"] != "planar"
           for run in (*summaries.values(), nyu)):
        raise ValueError("Scene runs do not use the selected common reconstruction settings")

    independent = {name: rows for name, rows in cases.items() if name != "freiburg3_long_office_household"}
    external = aggregate([case for seq in independent.values() for case in seq])
    stats = bootstrap_disocclusion(independent)
    data = {"all_tum_sources": sum(v["sources"] for v in summaries.values()),
            "all_tum_pairs": sum(v["views"] for v in summaries.values()), "independent_tum": external,
            "independent_intervals": stats, "sequences": summaries, "nyu_test": nyu, "metric_profile": calibration}
    (args.results / "report_summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    lines = ["# 实验结果", "", f"TUM 三段序列共完成 **{data['all_tum_sources']:,} 张单图重建**和"
             f" **{data['all_tum_pairs']:,} 个源帧与目标帧配对**。Freiburg 1 Room 和 Freiburg 2 Desk 从几何参数确认后才用于"
             f"评分，合计 {external['sources']:,} 张来源照片和 {external['views']:,} 个配对。", "",
             "## TUM 独立序列", "",
             "| 位移 | 配对数 | 全图覆盖率 | 新显露区域覆盖率 | 新显露区域深度命中率 | 新显露区域 PSNR |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, result in external["by_displacement"].items():
        all_pixels, hidden = result["all"], result["disoccluded"]
        confidence = stats[key]
        lines.append(f"| {float(key)*100:g} cm | {result['views']:,} | {pct(all_pixels['coverage'])} | "
                     f"{pct(hidden['coverage'])}（{interval(confidence['coverage_95pct_interval'])}） | "
                     f"{pct(hidden['depth_inlier_fraction'])}（{interval(confidence['depth_inlier_fraction_95pct_interval'])}） | "
                     f"{hidden['psnr_db_on_covered']:.2f} dB |")
    lines.extend(["", "括号内是按序列分别重采样 10 秒源帧时间块所得的 95% 区间。区间反映本次轨迹内的波动。"
                  "深度命中率把空洞计为未命中，PSNR 仅统计有渲染值的目标像素。", "",
                  "| TUM 序列 | 用途 | 来源图 | 配对数 | 原视角 AbsRel | 7 cm 新显露覆盖率 | 7 cm 新显露深度命中率 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, title, role in SCENES:
        result = summaries[name]
        hidden = result["by_displacement"]["0.070"]["disoccluded"]
        lines.append(f"| {title} | {role} | {result['sources']:,} | {result['views']:,} | "
                     f"{result['source_depth']['abs_rel']:.3f} | {pct(hidden['coverage'])} | {pct(hidden['depth_inlier_fraction'])} |")

    profile = calibration["metric_scale"]
    lines.extend(["", "## NYU Depth V2", "",
                  f"尺度倍率 **{profile:.5f}** 用 795 张官方训练组照片估计，网络保持冻结。"
                  f"独立测试的 {nyu['frames']} 张图得到 AbsRel **{nyu['abs_rel']:.3f}**、"
                  f"RMSE **{nyu['rmse_m']:.3f} m**、δ₁ **{pct(nyu['delta1'])}**。", "",
                  "## 几何开发检查", ""])
    if args.development.is_file():
        dev = json.loads(args.development.read_text())
        strip = dev["strip"]["by_displacement"]["0.115"]["disoccluded"]
        plane = dev["aligned-planar"]["by_displacement"]["0.115"]["disoccluded"]
        lines.extend([f"在 120 张办公室开发图上保持原来的深度预测，仅更换网格补全模块。约 11.5 cm 位移时，"
                      f"新显露区域覆盖率由 {pct(strip['coverage'])} 变为 {pct(plane['coverage'])}，"
                      f"深度命中率由 {pct(strip['depth_inlier_fraction'])} 变为 {pct(plane['depth_inlier_fraction'])}。", ""])
    synthetic_path = args.results / "synthetic_validation.json"
    if synthetic_path.is_file():
        synthetic = json.loads(synthetic_path.read_text())
        low, high = (synthetic["methods"]["planar"][key] for key in ("0.070", "0.115"))
        lines.extend([f"在 {synthetic['synthetic_scenes']} 个已知墙面和遮挡物的合成场景中，给源深度施加模糊和噪声，"
                      f"优化版在 7.0 cm、11.5 cm 位移下的新显露区域深度命中率分别为 "
                      f"{pct(low['depth_inlier_fraction'])} 和 {pct(high['depth_inlier_fraction'])}。"
                      f" [合成核验明细]({synthetic_path.as_posix()})", ""])
    matched_path = args.results / "geometry_holdout_check.json"
    if matched_path.is_file():
        matched = json.loads(matched_path.read_text())
        lines.extend(["从两段独立实拍序列各均匀抽取 120 张来源图，保持单目深度、相机和评分口径相同，"
                      "在同一项目中切换补全模块。表中只汇总约 7 cm 位移的配对。", "",
                      "| 序列 | 条带补全覆盖率 | 局部平面补全覆盖率 | 条带补全深度命中率 | 局部平面补全深度命中率 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for name, title, _ in SCENES[:2]:
            strip, plane = (matched[name][method]["by_displacement"]["0.070"]["disoccluded"]
                            for method in ("strip", "planar"))
            lines.append(f"| {title} | {pct(strip['coverage'])} | {pct(plane['coverage'])} | "
                         f"{pct(strip['depth_inlier_fraction'])} | {pct(plane['depth_inlier_fraction'])} |")
        lines.extend(["", f"[配对的几何开关明细]({matched_path.as_posix()})", ""])
    diagnostic_path = args.results / "occlusion_diagnosis.json"
    if diagnostic_path.is_file():
        diagnostic = json.loads(diagnostic_path.read_text())["sequences"]
        lines.extend(["## 遮挡误差定位", "",
                      "在诊断样本里，用传感器测距替换来源图的有效预测深度，然后重新走同一套网格与渲染流程。"
                      "这项检查用于估计源深度偏差对目标机位的影响。", ""])
        for name, title, _ in SCENES[:2]:
            baseline, replacement = (diagnostic[f"rgbd_dataset_{name}"][method]["by_displacement"]["0.070"]["disoccluded"]
                                     for method in ("single_image", "source_depth_replacement"))
            lines.append(f"- {title} 的 7 cm 新显露区域深度命中率由 {pct(baseline['depth_inlier_fraction'])} "
                         f"变为 {pct(replacement['depth_inlier_fraction'])}。")
        lines.extend(["", f"[源深度替换诊断]({diagnostic_path.as_posix()})", ""])
    budget_path = args.results / "mesh_budget_study.json"
    if budget_path.is_file():
        budget = json.loads(budget_path.read_text())
        lines.extend(["## 网格分辨率与导出开销", "",
                      f"办公室开发序列上固定 {budget['pairs']} 对约 7 cm 位移的机位、相同深度预测和相机参数。"
                      "构建时间和面数报告中位数，GLB 大小包含纹理。", "",
                      "| 网格最长边 | 三角面数 | CPU 构网格 | GLB 大小 | 新显露覆盖率 | 新显露深度命中率 |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: |"])
        for width, row in budget["grid_sizes"].items():
            hidden = row["metrics"]["disoccluded"]
            lines.append(f"| {width} px | {row['median_triangles']:,} | {row['median_meshing_seconds']:.3f} s | "
                         f"{row['median_glb_bytes'] / 10**6:.2f} MB | {pct(hidden['coverage'])} | "
                         f"{pct(hidden['depth_inlier_fraction'])} |")
        lines.extend(["", f"[网格分辨率测量明细]({budget_path.as_posix()})", ""])
    quantization_path = args.results / "quantization_evaluation.json"
    if quantization_path.is_file():
        settings = json.loads(quantization_path.read_text())
        timings = settings["latency_check"]["median_seconds"]
        complete_tum = settings.get("complete_independent_tum")
        tum_protocol = (f"TUM 列使用两段独立序列的 {complete_tum['fp32']['views']:,} 对机位。"
                        if complete_tum else "TUM 列使用两段独立序列的成对抽样。")
        lines.extend(["## CPU 轻量模式", "",
                      "用同一模型的 FP32 和 INT8 权重处理相同的输入。计时采用本机 CPU 单线程，"
                      f"仅计从 RGB 到预测深度的时间。{tum_protocol}", "",
                      "| 权重 | 大小 | 深度推理中位时间 | NYU AbsRel | 7 cm 新显露覆盖率 | 7 cm 新显露深度命中率 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for tag in ("fp32", "int8"):
            variant = settings["variants"][tag]
            tum = complete_tum[tag] if complete_tum else variant["tum"]["independent"]
            hidden = tum["by_displacement"]["0.070"]["disoccluded"]
            lines.append(f"| {tag.upper()} | {variant['weight_bytes']/10**6:.2f} MB | {timings[tag]:.3f} s | "
                         f"{variant['nyu']['abs_rel']:.4f} | {pct(hidden['coverage'])} | "
                         f"{pct(hidden['depth_inlier_fraction'])} |")
        lines.extend(["", f"[轻量模式测量明细]({quantization_path.as_posix()})", ""])
    report_links = []
    for label, name in (("曲线图", "novel_view_metrics.png"), ("PDF", "novel_view_metrics.pdf"),
                        ("机器可读汇总", "report_summary.json")):
        path = args.results / name
        if path.is_file():
            report_links.append(f"[{label}]({path.as_posix()})")
    report_links.append("[评测口径](EVALUATION.md)")
    lines.extend(["几何核验还覆盖了带斜率的隐藏墙面、RGB 轮廓引导、无深度差的颜色纹理、GLB 材质与相机。"
                  "新显露部分的测距依然比全图更难，特别是长基线下的细物体、反光和视锥外区域。", "",
                  " · ".join(report_links), ""])
    args.markdown.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.markdown} for {data['all_tum_pairs']:,} evaluated camera pairs", flush=True)


if __name__ == "__main__":
    main()
