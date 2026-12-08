"""Build a local results gallery with no external browser dependencies."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
from urllib.parse import quote


CSS = """
:root{color-scheme:light;--ink:#15243a;--muted:#526377;--line:#d8e0e7;--accent:#13665c;--surface:#fff}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f4f7f9;font:16px/1.6 "Scene Gallery Sans",system-ui,sans-serif}
a{color:var(--accent);text-underline-offset:3px}a:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
main{max-width:1160px;margin:auto;padding:56px clamp(16px,4vw,48px) 48px}
.hero{display:grid;grid-template-columns:1fr 1.1fr;gap:42px;align-items:center;margin-bottom:45px}
h1,h2,h3,p{margin-top:0}h1{font-size:clamp(34px,5vw,64px);letter-spacing:-.045em;line-height:1.12;margin-bottom:16px}
h2{margin:36px 0 14px;font-size:24px;letter-spacing:-.025em}h3{margin:0 0 6px;font-size:18px}
.intro{max-width:38em;color:var(--muted);margin-bottom:22px}
.actions{display:flex;flex-wrap:wrap;align-items:center;gap:14px}
.primary{background:var(--accent);color:white;text-decoration:none;padding:8px 14px;border-radius:7px;font-weight:650}
.cover{width:100%;max-height:360px;object-fit:cover;border-radius:16px;border:1px solid var(--line);display:block}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.cards article,.table{background:var(--surface);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.cards img{width:100%;display:block;aspect-ratio:4/3;object-fit:cover}.cardbody{padding:16px 18px}.cardbody p{color:var(--muted);margin-bottom:12px;font-size:14px}
.table{overflow:auto}table{border-collapse:collapse;width:100%;min-width:680px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:10px 14px;border-bottom:1px solid var(--line)}thead{background:#eaf0f3}
tbody tr:last-child td{border-bottom:0}.note{margin:10px 0 0;color:var(--muted);font-size:14px}
figure{margin:0}figure img{display:block;width:100%;border:1px solid var(--line);border-radius:12px}figcaption{color:var(--muted);margin:8px 0 0;font-size:14px}
footer{margin-top:40px;border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:14px}
@media(max-width:760px){.hero{grid-template-columns:1fr;gap:20px;margin-bottom:24px}.cards{grid-template-columns:1fr}}
"""


def gallery(root, manifest, output):
    info = json.loads(manifest.read_text(encoding="utf-8"))
    font = b64encode((root / "fonts/gallery_zh.ttf").read_bytes()).decode("ascii")
    font_css = ("@font-face{font-family:'Scene Gallery Sans';font-weight:100 900;font-display:swap;"
                f"src:url(data:font/ttf;base64,{font}) format('truetype')" "}")

    def link(rel):
        path = (root / rel).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(path.relative_to(output.parent.resolve()).as_posix())

    def percent(value):
        return f"{value:.1%}" if value is not None else "—"

    hero = info["scenes"][0]
    cards = []
    for scene in info["scenes"]:
        title = escape(scene["title"])
        cards.append(f"""<article><img src="{link(scene['image'])}" alt="{title}" loading="lazy">
        <div class="cardbody"><h3>{title}</h3><p>{escape(scene['description'])}</p>
        <div class="actions"><a href="{link(scene['viewer'])}">3D 查看</a><a href="{link(scene['mesh'])}">GLB</a>
        <a href="{link(scene['video'])}">漫游视频</a></div></div></article>""")

    rows = []
    for experiment in info["experiments"]:
        summary = json.loads((root / experiment["summary"]).read_text(encoding="utf-8"))
        for position, (distance, result) in enumerate(summary["by_displacement"].items()):
            name = escape(experiment["label"]) if position == 0 else ""
            rows.append(f"<tr><td>{name}</td><td>{float(distance) * 100:g} cm</td><td>{result['views']:,}</td>"
                        f"<td>{percent(result['all']['coverage'])}</td><td>{percent(result['disoccluded']['coverage'])}</td>"
                        f"<td>{percent(result['disoccluded']['depth_inlier_fraction'])}</td></tr>")
    output.write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>单图室内场景重建</title><style>{font_css}{CSS}</style></head><body><main>
<section class="hero"><div><h1>单图室内场景重建</h1>
<p class="intro">给定一张 RGB 照片，用单目深度和分层纹理网格重建附近可探索的 3D 场景。</p>
<div class="actions"><a class="primary" href="{link(hero['viewer'])}">打开交互 3D</a>
<a href="{link(info['reel'])}">三场景视频</a><a href="{link('README.md')}">项目与复现</a>
<a href="{link('RESULTS.md')}">实验结果</a></div></div>
<img class="cover" src="{link(hero['image'])}" alt="来自 TUM 的室内示例照片"></section>
<h2>实拍留出视角</h2><figure><img src="{link(info['panel'])}" alt="对齐的单图输入、预测深度、实拍目标帧和 3D 渲染结果">
<figcaption>实拍目标帧和渲染图使用同一相机位姿。遮挡后的纹理来自局部背景估计。</figcaption></figure>
<h2>试玩 3D 场景</h2><div class="cards">{''.join(cards)}</div>
<h2>实拍轨迹评测</h2><div class="table"><table><thead><tr><th>序列</th><th>位移</th><th>配对数</th><th>全图覆盖</th>
<th>新显露覆盖</th><th>新显露深度命中</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="note">深度命中将空洞计为未命中。覆盖率只表示有渲染值，深度与纹理仍可能有偏差。</p>
<footer><a href="{link('EVALUATION.md')}">评测协议</a> · <a href="{link('THIRD_PARTY.md')}">数据来源与许可</a></footer></main></body></html>
""", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("gallery.html"))
    args = parser.parse_args(argv)
    gallery(args.output.parent, args.manifest, args.output)


if __name__ == "__main__":
    main()
