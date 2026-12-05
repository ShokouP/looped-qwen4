"""Check image input on a running looped Qwen4 server and record the evidence.

The server must be started with the matching Qwen4 vision projector, for
example:

    python serve.py 2x-q4 --models D:/train/models/Qwen4-35B-A3B \
        --mmproj D:/train/models/Qwen4-35B-A3B/ggml-org-Q4_K_M/mmproj-Qwen4-35B-A3B-BF16.gguf \
        --context 2048 --port 8019 --container qwen4-image-2x
"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
from urllib.request import Request, urlopen
import zlib

from serve import CATALOG


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 30, 30)
BLUE = (30, 60, 200)
GREEN = (20, 140, 60)

SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}


class Canvas:
    """A small RGB canvas, enough to draw legible test images without Pillow."""

    def __init__(self, width, height, background=WHITE):
        self.width = width
        self.height = height
        self.rows = [bytearray(bytes(background) * width) for _ in range(height)]

    def point(self, x, y, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.rows[y][3 * x:3 * x + 3] = bytes(color)

    def rectangle(self, left, top, right, bottom, color):
        for y in range(max(0, top), min(self.height, bottom)):
            for x in range(max(0, left), min(self.width, right)):
                self.point(x, y, color)

    def disc(self, center_x, center_y, radius, color):
        for y in range(max(0, center_y - radius), min(self.height, center_y + radius + 1)):
            for x in range(max(0, center_x - radius), min(self.width, center_x + radius + 1)):
                if (x - center_x) ** 2 + (y - center_y) ** 2 <= radius * radius:
                    self.point(x, y, color)

    def triangle(self, apex, base_left, base_right, color):
        (ax, ay), (lx, ly), (rx, ry) = apex, base_left, base_right
        top, bottom = max(0, min(ay, ly, ry)), min(self.height, max(ay, ly, ry) + 1)
        for y in range(top, bottom):
            left = right = None
            for (x0, y0), (x1, y1) in (((lx, ly), (ax, ay)), ((ax, ay), (rx, ry)), ((lx, ly), (rx, ry))):
                if y0 == y1 or not (min(y0, y1) <= y <= max(y0, y1)):
                    continue
                x = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
                left = x if left is None else min(left, x)
                right = x if right is None else max(right, x)
            if left is not None and right is not None:
                for x in range(max(0, int(round(left))), min(self.width, int(round(right)) + 1)):
                    self.point(x, y, color)

    def digit(self, digit, left, top, width, height, thickness, color):
        segments = set(SEGMENTS[digit])

        def box(x0, y0, x1, y1):
            self.rectangle(left + x0, top + y0, left + x1, top + y1, color)

        half = height // 2
        if "a" in segments:
            box(thickness, 0, width - thickness, thickness)
        if "d" in segments:
            box(thickness, height - thickness, width - thickness, height)
        if "g" in segments:
            box(thickness, half - thickness // 2, width - thickness, half + thickness // 2)
        if "f" in segments:
            box(0, thickness, thickness, half)
        if "e" in segments:
            box(0, half, thickness, height - thickness)
        if "b" in segments:
            box(width - thickness, thickness, width, half)
        if "c" in segments:
            box(width - thickness, half, width, height - thickness)

    def png(self):
        payload = b"".join(b"\x00" + bytes(row) for row in self.rows)

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(payload, 9)) + chunk(b"IEND", b""))


def digits_image():
    canvas = Canvas(640, 320)
    canvas.digit("4", 60, 30, 180, 260, 36, BLACK)
    canvas.digit("2", 380, 30, 180, 260, 36, BLACK)
    return canvas.png()


def digits_alt_image():
    canvas = Canvas(640, 320)
    canvas.digit("3", 60, 30, 180, 260, 36, BLACK)
    canvas.digit("7", 380, 30, 180, 260, 36, BLACK)
    return canvas.png()


def text_image():
    """An anti-aliased text image; needs Pillow, which the other images do not."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    image = Image.new("RGB", (800, 300), WHITE)
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in ("C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(candidate, 140)
            break
        except OSError:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=140)
        except TypeError:
            font = ImageFont.load_default()
    draw.text((40, 60), "QWEN4 37", font=font, fill=BLACK)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def shapes_image():
    canvas = Canvas(480, 480)
    canvas.disc(120, 140, 70, RED)
    canvas.rectangle(280, 70, 440, 230, BLUE)
    canvas.triangle((240, 420), (140, 300), (340, 300), GREEN)
    return canvas.png()


def http(port, path, data=None, timeout=300):
    body = None if data is None else json.dumps(data).encode("utf-8")
    request = Request(f"http://127.0.0.1:{port}{path}", data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def health(port):
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
        return json.loads(response.read() or b"{}")


def data_uri(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def ask(port, image, question, max_tokens=96):
    payload = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri(image)}},
                {"type": "text", "text": question},
            ],
        }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
    }
    result = http(port, "/v1/chat/completions", payload)
    choice = result["choices"][0]
    return {
        "content": choice["message"]["content"],
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage"),
        "timings": result.get("timings"),
    }


def text_question(port, question, max_tokens=24):
    payload = {
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
    }
    result = http(port, "/v1/chat/completions", payload)
    return result["choices"][0]["message"]["content"]


def describe(port, image, question, patterns):
    observed = ask(port, image, question)
    answer = observed["content"]
    lowered = answer.lower()
    hits = {key: bool(re.search(pattern, lowered)) for key, pattern in patterns.items()}
    return {**observed, "checks": hits, "all_checks": all(hits.values())}


def runtime_log(container, image_size):
    if not container:
        return ["no container given"], False
    observed = subprocess.run(["docker", "logs", container], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, check=True, encoding="utf-8", errors="replace").stdout
    keep = [line for line in observed.splitlines() if any(token in line.lower() for token in (
        "qwen4 loop:", "mmproj", "clip", "mtmd", "vision", "image", "model buffer size",
        "offloaded", "lazy", "kv buffer",
    ))]
    loaded = any("mmproj" in line.lower() for line in keep) or any(
        "clip" in line.lower() or "vision" in line.lower() for line in keep)
    return keep, loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=CATALOG["variants"])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--container")
    parser.add_argument("--assets", type=Path, default=Path(__file__).resolve().parent / "image-smoke-assets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    alias = f"qwen4-loop-{args.variant}" + ("-baseline" if args.baseline else "")
    models = http(args.port, "/v1/models")["data"]
    assert alias in {item["id"] for item in models}, "Unexpected running model"

    args.assets.mkdir(parents=True, exist_ok=True)
    images = {"digits": digits_image(), "digits_alt": digits_alt_image(), "shapes": shapes_image()}
    rendered = text_image()
    if rendered is not None:
        images["text"] = rendered
    files = {}
    for name, data in images.items():
        path = args.assets / f"{name}.png"
        path.write_bytes(data)
        files[name] = {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    state = health(args.port)
    log, projector_loaded = runtime_log(args.container, None)
    expected_schedule = "" if args.baseline else (
        f"{CATALOG['variants'][args.variant]['passes']} passes over layers 20..23")
    schedule_ok = not expected_schedule or any(expected_schedule in line for line in log)

    digits = describe(args.port, images["digits"],
                      "What number is written in the image? Answer with digits only.",
                      {"mentions_42": r"\b42\b|四十二"})
    digits_alt = describe(args.port, images["digits_alt"],
                          "What number is written in the image? Answer with digits only.",
                          {"mentions_37": r"\b37\b|三十七"})
    alt_not_42 = not bool(re.search(r"\b42\b|四十二", digits_alt["content"].lower()))
    shapes = describe(args.port, images["shapes"],
                      "List the three shapes in this image and the colour of each. One short line each.",
                      {"red_circle": r"red", "circle": r"circle|round|圆",
                       "blue_square": r"blue", "square": r"square|正方|方",
                       "green_triangle": r"green", "triangle": r"triang|三角"})
    text = None
    if "text" in images:
        text = describe(args.port, images["text"], "Transcribe the text in the image exactly.",
                        {"mentions_qwen4": r"qwen4", "mentions_37": r"\b37\b"})
    control = text_question(args.port, "What is the capital of Japan? Answer in one word.")

    record = {
        "variant": alias,
        "health": state,
        "projector_loaded": projector_loaded,
        "loop_schedule_verified": schedule_ok,
        "images": files,
        "questions": {"digits": digits, "digits_alt": digits_alt, "shapes": shapes},
        "text_control": {"answer": control, "mentions_tokyo": bool(re.search(r"tokyo", control, re.I))},
        "image_checks": {
            "digits_answer": digits["all_checks"],
            "digits_alt_answer": digits_alt["all_checks"],
            "digits_alt_not_42": alt_not_42,
            "shapes_answer": shapes["all_checks"],
            "text_answer": None if text is None else text["all_checks"],
        },
        "execution": log,
    }
    if text is not None:
        record["questions"]["text"] = text
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("variant", "projector_loaded", "loop_schedule_verified",
                                                   "image_checks")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
