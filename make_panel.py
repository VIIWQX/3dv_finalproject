"""Build a four-panel figure from a TUM demonstration directory."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    items = (("Single input photo", "input.jpg"), ("Predicted source depth", "depth.png"),
             ("Held-out camera photograph", "heldout_real.jpg"), ("Rendered 3D mesh at the same pose", "heldout_render.jpg"))
    width, height = 480, 360
    margin, spacing, caption = 24, 18, 40
    panel = Image.new("RGB", (2 * width + 2 * margin + spacing, 2 * (height + caption) + 2 * margin + spacing),
                      (245, 246, 248))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=22)
    for index, (label, filename) in enumerate(items):
        x = margin + index % 2 * (width + spacing)
        y = margin + index // 2 * (height + caption + spacing)
        draw.text((x, y), label, font=font, fill=(24, 36, 52))
        with Image.open(args.demo / filename) as source:
            image = ImageOps.fit(source.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
        panel.paste(image, (x, y + caption))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    panel.save(args.output)


if __name__ == "__main__":
    main()
