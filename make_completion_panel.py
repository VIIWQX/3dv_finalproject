"""Build the matched desk overview and detail for the inpainted model."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("photograph", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    width, gap, margin = 386, 18, 24
    sheet = Image.new("RGB", (3 * width + 2 * gap + 2 * margin, 661), "#f4f7fa")
    draw = ImageDraw.Draw(sheet)
    text = ImageFont.load_default(size=19)
    headline = ImageFont.load_default(size=27)
    draw.text((margin, 18), "Background completion at the same held-out camera pose", fill="#16273c", font=headline)
    for index, (path, label) in enumerate(((args.before, "Original mesh"), (args.after, "Inpainted 3D patches"),
                                          (args.photograph, "Captured target view"))):
        with Image.open(path) as picture:
            image = picture.convert("RGB")
        w, h = image.size
        region = tuple(round(length * fraction) for length, fraction in ((w, .07), (h, .025), (w, .60), (h, .39)))
        x = margin + index * (width + gap)
        draw.text((x, 70), label, fill="#16273c", font=text)
        overview = image.resize((width, 288), Image.Resampling.LANCZOS)
        sheet.paste(overview, (x, 101))
        x0, y0, x1, y1 = region
        outline = (x + x0 * width / w, 101 + y0 * 288 / h, x + x1 * width / w, 101 + y1 * 288 / h)
        draw.rectangle(outline, outline="#42dbc5", width=3)
        detail = ImageOps.contain(image.crop(region), (width, 219), Image.Resampling.LANCZOS)
        sheet.paste(detail, (x + (width - detail.width) // 2, 413))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)


if __name__ == "__main__":
    main()
