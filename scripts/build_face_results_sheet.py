"""Combine face restoration input/output pairs into one comparison PNG."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def get_font(size):
    candidates = (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_pair(canvas, draw, x, y, width, height, label, image_path, heading, font):
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=16,
        fill=(255, 255, 255),
        outline=(219, 229, 224),
        width=2,
    )
    draw.text((x + 18, y + 14), heading, font=font, fill=(47, 89, 75))
    image = Image.open(image_path).convert("RGB")
    box = (x + 14, y + 52, x + width - 14, y + height - 14)
    box_width, box_height = box[2] - box[0], box[3] - box[1]
    scale = min(box_width / image.width, box_height / image.height)
    display_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(display_size, Image.Resampling.LANCZOS)
    image_x = box[0] + (box_width - image.width) // 2
    image_y = box[1] + (box_height - image.height) // 2
    canvas.paste(image, (image_x, image_y))
    draw.text((x + 18, y + height - 31), label, font=get_font(14), fill=(113, 126, 119))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("INPUT", "OUTPUT"),
        required=True,
        help="input image and its restored output; repeat for each sample",
    )
    parser.add_argument("--output", default="outputs/codeformer_results.png")
    args = parser.parse_args()

    pairs = [(Path(source), Path(restored)) for source, restored in args.pair]
    missing = [path for pair in pairs for path in pair if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing image files: " + ", ".join(map(str, missing)))

    sheet_width = 1320
    margin = 30
    gap = 24
    card_width = (sheet_width - 2 * margin - gap) // 2
    card_height = 780
    row_header = 42
    row_gap = 22
    title_height = 90
    sheet_height = title_height + len(pairs) * (row_header + card_height + row_gap) + margin
    canvas = Image.new("RGB", (sheet_width, sheet_height), (246, 249, 247))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), "CodeFormer 人脸修复结果", font=get_font(30), fill=(32, 54, 46))
    draw.text((margin, 60), "左侧为输入图片，右侧为修复输出", font=get_font(16), fill=(106, 124, 114))

    for index, (source, restored) in enumerate(pairs):
        row_y = title_height + index * (row_header + card_height + row_gap)
        draw.text((margin, row_y), source.name, font=get_font(18), fill=(40, 74, 60))
        card_y = row_y + row_header
        draw_pair(canvas, draw, margin, card_y, card_width, card_height, str(source), source,
                  "输入原图", get_font(20))
        draw_pair(canvas, draw, margin + card_width + gap, card_y, card_width, card_height,
                  str(restored), restored, "CodeFormer修复结果", get_font(20))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)
    print(f"Comparison sheet written to {output.resolve()}")


if __name__ == "__main__":
    main()
