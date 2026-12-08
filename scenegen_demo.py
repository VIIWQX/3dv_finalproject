"""Build a portable, object-centric demo with an offline WebGL turntable."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import trimesh
from trimesh.resources import get_bytes

from desktop_objects import make_desk


ROOT = Path(__file__).resolve().parent
DESK = ROOT / "outputs/completion/desk"
SCENEGEN = ROOT / "outputs/scenegen"
DESK_OBJECTS = [("monitor", "显示器"), ("keyboard", "键盘"), ("mug", "杯子"), ("tape", "胶带卷")]
REFERENCE_OBJECTS = [("left_chair", "左侧单椅"), ("sofa", "沙发"), ("table", "茶几"), ("right_chair", "右侧单椅")]


def data_url(path, media_type):
    return f"data:{media_type};base64," + b64encode(path.read_bytes()).decode("ascii")


def thumbnail(photo, mask_path):
    with Image.open(mask_path) as mask:
        mask = mask.convert("L").point(lambda value: 255 if value > 127 else 0)
    cutout = photo.copy()
    cutout.putalpha(mask)
    cutout = cutout.crop(mask.getbbox())
    cutout.thumbnail((188, 94), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (208, 108), "#f0f2ed")
    canvas.alpha_composite(cutout, ((208 - cutout.width) // 2, (108 - cutout.height) // 2))
    with BytesIO() as stream:
        canvas.convert("RGB").save(stream, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + b64encode(stream.getvalue()).decode("ascii")


def make_reference(source, target):
    # The repository's supplied reference CAD meshes, framed as foreground objects.
    original = trimesh.load_scene(source, process=False)
    scene = trimesh.Scene()
    for index, (label, _) in enumerate(REFERENCE_OBJECTS):
        node = "raw_model.obj" + (f"_{index}" if index else "")
        pose, mesh = original.graph[node]
        part = original.geometry[mesh].copy()
        part.visual.material.metallicFactor = 0.
        part.visual.material.roughnessFactor = .85
        if part.visual.material.baseColorTexture is not None:
            part.visual.material.baseColorFactor = [255, 255, 255, 255]
        scene.add_geometry(part, node_name=label, geom_name=label, transform=pose)
    scene.export(target)


def make_case(key, name, summary, photo_path, mask_preview, object_masks, glb, elevation, azimuth):
    with Image.open(photo_path) as image:
        photo = image.convert("RGB")
    return {
        "id": key, "name": name, "summary": summary, "elevation": elevation, "azimuth": azimuth,
        "photo": data_url(photo_path, "image/jpeg"), "maskPreview": data_url(mask_preview, "image/jpeg"),
        "glb": b64encode(glb.read_bytes()).decode("ascii"), "objects": [
            {"id": label, "name": name, "thumbnail": thumbnail(photo, mask)}
            for label, name, mask in object_masks],
    }


def write_demo(output, with_reference):
    output.mkdir(parents=True, exist_ok=True)
    desk_glb = output / "desk.glb"
    make_desk(DESK, desk_glb)
    desk_masks = ROOT / "examples/scenegen_desk_masks"
    cases = [make_case(
        "desk", "TUM 办公桌", "MoGe-2 深度定位 · 物体几何拟合 · 屏幕和键盘使用原图纹理",
        DESK / "input.jpg", SCENEGEN / "tum_desk/tum_desk_masks.jpg",
        [(label, name, desk_masks / f"{label}.png") for label, name in DESK_OBJECTS], desk_glb, 0.42, 0.37,
    )]
    if with_reference:
        source = SCENEGEN / "official_0005153"
        reference_glb = output / "living-room-reference.glb"
        make_reference(source / "reference.glb", reference_glb)
        masks = [(label, name, source / f"source_masks/{index:02d}_{label}.png")
                 for index, (label, name) in enumerate(REFERENCE_OBJECTS)]
        cases.append(make_case(
            "living", "客厅参考", "3D-FUTURE 官方参考网格 · 来自 SceneGen 仓库",
            source / "masked_images_test/official_0005153/scene.jpg", source / "official_0005153_masks.jpg",
            masks, reference_glb, 0.48, -0.87,
        ))
    with ZipFile(BytesIO(get_bytes("templates/viewer.zip"))) as archive:
        code = archive.read("viewer.html.template").decode("utf-8")
    start = code.index("<script>") + len("<script>")
    end = code.index("var camera,controls,scene,renderer,tracklight;", start)
    library = code[start:end]
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    subset = ROOT / "fonts/scenegen_demo_zh.woff2"
    if subset.is_file():
        font_rule = ('@font-face{font-family:"SceneDemo";font-display:swap;font-weight:400 700;'
                     f'src:url({data_url(subset, "font/woff2")}) format("woff2")}}')
    else:
        font_rule = ""
    page = template.replace("/* EMBED_FONT */", font_rule)
    page = page.replace("/* EMBED_THREE */", library)
    page = page.replace("/* EMBED_CASES */", json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c"))
    notices = "\n".join((ROOT / "licenses" / name).read_text(encoding="utf-8") for name in
                        ("three-r115-MIT.txt", "trimesh-MIT.txt", "noto-sans-sc-OFL.txt"))
    page = page.replace("<!-- EMBED_NOTICES -->", f"<!--\n{notices}\n-->")
    target = output / "index.html"
    target.write_text(page, encoding="utf-8")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/scenegen_demo")
    parser.add_argument("--reference", action="store_true", help="Include the locally prepared official CAD example")
    args = parser.parse_args(argv)
    print(write_demo(args.output, args.reference))


if __name__ == "__main__":
    main()
