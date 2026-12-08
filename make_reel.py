"""Combine real source photos and their rendered 3D walkthroughs in a single video."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from imageio_ffmpeg import read_frames
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from render import write_video


SIZE = (1280, 720)


def fit(image, width, height):
    return ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)


def segment(root, scene):
    start_x, start_y = 52, 162
    reference_box = (52, 200, 480, 522)
    video_box = (513, 200, 1228, 615)
    backdrop = Image.new("RGB", SIZE, "#101b2b")
    draw = ImageDraw.Draw(backdrop)
    heading = ImageFont.load_default(size=43)
    body = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=15)
    draw.text((start_x, 49), scene["reel_title"], fill="#f0f5fc", font=heading)
    draw.text((start_x, 107), "One RGB photograph to a layered 3D scene", fill="#b6c7df", font=body)
    draw.text((reference_box[0], start_y), "Single input photo", fill="#bdcdeb", font=body)
    draw.text((video_box[0], start_y), "Camera motion rendered from the mesh", fill="#bdcdeb", font=body)
    draw.text((start_x, 659), "TUM RGB-D · Sturm et al., IROS 2012 · CC BY 4.0", fill="#a9bdd8", font=small)
    for x0, y0, x1, y1 in (reference_box, video_box):
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), fill="#1b2c43", outline="#395474")
    with Image.open(root / scene["image"]) as source:
        photo = fit(source.convert("RGB"), reference_box[2] - reference_box[0], reference_box[3] - reference_box[1])
    backdrop.paste(photo, (reference_box[0] + (reference_box[2] - reference_box[0] - photo.width) // 2,
                           reference_box[1] + (reference_box[3] - reference_box[1] - photo.height) // 2))

    with closing(read_frames(str(root / scene["video"]), pix_fmt="rgb24")) as pipe:
        info = next(pipe)
        for pixels in pipe:
            view = fit(Image.frombytes("RGB", info["size"], pixels), video_box[2] - video_box[0], video_box[3] - video_box[1])
            canvas = backdrop.copy()
            canvas.paste(view, (video_box[0] + (video_box[2] - video_box[0] - view.width) // 2,
                                video_box[1] + (video_box[3] - video_box[1] - view.height) // 2))
            yield np.asarray(canvas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    scenes = json.loads(args.manifest.read_text(encoding="utf-8"))["scenes"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = (frame for scene in scenes for frame in segment(args.manifest.parent, scene))
    write_video(args.output, frames, SIZE)


if __name__ == "__main__":
    main()
