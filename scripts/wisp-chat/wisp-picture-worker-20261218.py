#!/usr/bin/env python3
"""Turns a picture from the web into plain pixels, or plain pixels into a JPEG, inside Wisp's sandbox.

wisp-web-tools-mcp-20261212.py runs it through wisp-sandbox-20261218.py with the Python that has Pillow (Wisp's venv),
never on its own:

  decode KIND SIDE   stdin: the picture's bytes; KIND is what its first bytes say it is (jpeg, png, gif, webp, bmp or
                     avif), and only that reader is tried. stdout: one line of JSON (its format, size and whether it
                     moves, and the size it is shown at), then its first frame as RGB pixels, at most SIDE pixels on
                     its longer side, turned the way its EXIF says and with see-through parts on white.
  encode BUDGET      stdin: one line of JSON (width and height), then exactly that many RGB pixels. stdout: one line
                     of JSON (the size and quality it was drawn at), then a JPEG of at most BUDGET bytes, smaller
                     when it has to be.

Reading and drawing are two runs on purpose: the run that reads the web's bytes hands back nothing but pixels, so even
a picture that took over its reader can't choose the bytes of the JPEG Wisp's chat decodes. Any failure exits 2 with
a short reason on stderr (the tools log it; it never reaches the chat).

By Astra.
"""
import io
import json
import sys
import warnings

FORMATS = {"jpeg": "JPEG", "png": "PNG", "gif": "GIF", "webp": "WEBP", "bmp": "BMP", "avif": "AVIF"}
MAX_INPUT = 25_000_000   # bytes of picture
MAX_PIXELS = 50_000_000  # Pillow refuses more (a small file can unpack to a huge picture)
MAX_SIDE = 4096          # the most a caller may ask for
QUALITIES = (85, 75, 65, 55)


def fail(why):
    sys.stderr.write(f"wisp-picture-worker: {why}\n")
    sys.exit(2)


def decode(kind, side):
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    data = sys.stdin.buffer.read(MAX_INPUT + 1)
    if len(data) > MAX_INPUT:
        fail("the picture is too big")
    image = Image.open(io.BytesIO(data), formats=[FORMATS[kind]])
    facts = {"format": kind, "width": image.width, "height": image.height,
             "animated": bool(getattr(image, "is_animated", False))}
    # An animated PNG may carry a still picture of its own (its default image) for programs that can't animate;
    # Pillow makes it frame 0, so the animation's first frame is frame 1.
    image.seek(1 if facts["animated"] and image.info.get("default_image") else 0)
    if image.format == "JPEG":
        image.draft("RGB", (side, side))  # a big JPEG is read at a smaller scale straight away
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:  # alpha, or a see-through colour (tRNS)
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image)
    image = image.convert("RGB")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    facts.update(shown_width=image.width, shown_height=image.height)
    out = sys.stdout.buffer
    out.write(json.dumps(facts).encode("ascii") + b"\n")
    out.write(image.tobytes())
    out.flush()


def encode(budget):
    from PIL import Image
    spec = json.loads(sys.stdin.buffer.readline(1024))
    width, height = int(spec["width"]), int(spec["height"])
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        fail("the size is out of range")
    pixels = sys.stdin.buffer.read(width * height * 3 + 1)
    if len(pixels) != width * height * 3:
        fail("the pixels don't match the size")
    image = Image.frombytes("RGB", (width, height), pixels)
    for _ in range(8):
        for quality in QUALITIES:
            jpeg = io.BytesIO()
            image.save(jpeg, "JPEG", quality=quality, optimize=True)
            if jpeg.tell() <= budget:
                out = sys.stdout.buffer
                out.write(json.dumps({"width": image.width, "height": image.height, "quality": quality,
                                      "bytes": jpeg.tell()}).encode("ascii") + b"\n")
                out.write(jpeg.getvalue())
                out.flush()
                return
        image = image.resize((max(1, image.width * 4 // 5), max(1, image.height * 4 // 5)),
                             Image.Resampling.LANCZOS)
    fail("it doesn't fit the budget")


def main(argv):
    try:
        if len(argv) == 3 and argv[0] == "decode" and argv[1] in FORMATS:
            side = int(argv[2])
            if not 16 <= side <= MAX_SIDE:
                fail("the side is out of range")
            decode(argv[1], side)
        elif len(argv) == 2 and argv[0] == "encode":
            budget = int(argv[1])
            if not 10_000 <= budget <= 5_000_000:
                fail("the budget is out of range")
            encode(budget)
        else:
            fail("usage: decode KIND SIDE | encode BUDGET")
    except SystemExit:
        raise
    except Exception as error:  # noqa: BLE001 - any reader error is one short line and exit 2
        fail(type(error).__name__)


if __name__ == "__main__":
    main(sys.argv[1:])
