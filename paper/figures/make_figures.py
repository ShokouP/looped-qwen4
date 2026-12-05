"""Generate the figures for the technical report."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

HERE = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})

GDN = "#5b8bd0"
QSA = "#e08a4e"
TAIL = "#9aa3ad"
LOOP = "#c0392b"


def figure_qwen4_architecture():
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.6, 3.0), gridspec_kw={"height_ratios": [1.0, 1.35]})

    # (a) layer map: 40 layers in two rows of 20
    for index in range(40):
        row, column = divmod(index, 20)
        full_attention = index % 4 == 3
        color = QSA if full_attention else GDN
        edge = LOOP if 20 <= index <= 23 else "#333333"
        width = 1.6 if 20 <= index <= 23 else 0.6
        top.add_patch(patches.Rectangle(
            (column + 0.1, 1 - row - 0.55), 0.8, 0.45, facecolor=color,
            edgecolor=edge, linewidth=width))
        top.text(column + 0.5, 1 - row - 0.325, str(index), ha="center", va="center",
                 color="white", fontsize=4.6)
    top.set_xlim(0, 20)
    top.set_ylim(-1.2, 1.15)
    top.axis("off")
    top.text(0.0, 1.12, "(a) layer map: linear attention (blue), sparse attention (orange)",
             fontsize=7.5, va="top")
    top.text(20.0, 1.12, "loop block 20–23", ha="right", fontsize=7.5, va="top", color=LOOP)
    top.text(10.0, -1.0,
             "3 : 1 linear : sparse · mixture-of-experts feed-forward in every layer · "
             "PLE n-gram lookup at layer 2 · vision encoder injects image embeddings",
             ha="center", fontsize=6.4, color="#444")

    # (b) execution schedules
    rows = [
        ("1×", [("pre", 24), ("tail", 16)]),
        ("2×", [("pre", 24), ("loop", 4), ("tail", 16)]),
        ("3×", [("pre", 24), ("loop", 4), ("loop", 4), ("tail", 16)]),
    ]
    colors = {"pre": TAIL, "tail": TAIL, "loop": LOOP}
    for row_index, (label, segments) in enumerate(rows):
        position = 0.0
        for name, length in segments:
            bottom.barh(row_index, length, left=position, height=0.55,
                        color=colors[name], edgecolor="white", linewidth=0.8,
                        alpha=1.0 if name == "loop" else 0.55)
            if name == "loop":
                bottom.text(position + length / 2, row_index, "20–23", ha="center",
                            va="center", fontsize=5.6, color="white")
            position += length
        bottom.text(position + 1.2, row_index, f"{int(position)} steps", va="center", fontsize=7)
    bottom.set_xlim(0, 58)
    bottom.set_yticks(range(3))
    bottom.set_yticklabels([label for label, _ in rows])
    bottom.set_xlabel("graph layer steps (weights shared)", fontsize=7.5)
    bottom.set_ylim(-0.6, 2.6)
    bottom.text(0.0, 2.45, "(b) schedules: base 40 steps plus 4 extra steps per added pass",
                fontsize=7.5, va="top")
    bottom.spines["left"].set_visible(False)
    bottom.tick_params(axis="y", length=0)

    figure.tight_layout(h_pad=0.4)
    figure.savefig(HERE / "fig1-architecture.png")
    plt.close(figure)


def figure_slh_results():
    groups = ["A", "B", "C", "E", "F"]
    math = [49, 55, 51, 52, 53]
    code = [29, 33, 29, 29, 29]
    decode = [37.18, 58.67, 57.42, 60.54, 57.95]
    x = np.arange(len(groups))
    width = 0.36

    figure, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.2),
                                         gridspec_kw={"width_ratios": [1.5, 1.0]})
    left.bar(x - width / 2, math, width, color=GDN, label="GSM8K math /64")
    left.bar(x + width / 2, code, width, color=QSA, label="MBPP code /64")
    for index, (a, b) in enumerate(zip(math, code)):
        left.text(index - width / 2, a + 0.8, str(a), ha="center", fontsize=6.4)
        left.text(index + width / 2, b + 0.8, str(b), ha="center", fontsize=6.4)
    left.set_xticks(x)
    left.set_xticklabels([f"{g}" for g in groups])
    left.set_ylabel("correct answers")
    left.set_ylim(0, 74)
    left.legend(frameon=False, fontsize=6.4, loc="upper center", ncol=2,
                bbox_to_anchor=(0.5, 1.02))
    left.set_title("(a) frozen 136-task panel", fontsize=8)

    right.bar(x, decode, 0.55, color="#7f8c8d")
    for index, value in enumerate(decode):
        right.text(index, value + 0.8, f"{value:.1f}", ha="center", fontsize=6.2)
    right.set_xticks(x)
    right.set_xticklabels(groups)
    right.set_ylabel("decode ms/token")
    right.set_ylim(0, 70)
    right.set_title("(b) interleaved decode latency", fontsize=8)

    figure.tight_layout()
    figure.savefig(HERE / "fig2-slh-results.png")
    plt.close(figure)


def figure_runtime_cost():
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.2),
                                         gridspec_kw={"width_ratios": [1, 1.25]})
    builds = ["1×", "2×"]
    decode = [13.223, 14.105]
    left.bar(builds, decode, 0.5, color=[TAIL, LOOP])
    for index, value in enumerate(decode):
        left.text(index, value + 0.12, f"{value:.3f}", ha="center", fontsize=7)
    left.annotate("+6.67%", xy=(1, 14.105), xytext=(0.62, 15.2),
                  fontsize=7.5, color=LOOP,
                  arrowprops={"arrowstyle": "->", "color": LOOP, "lw": 0.8})
    left.set_ylim(0, 17)
    left.set_ylabel("decode ms/token")
    left.set_title("(a) single-user decode, Q4_K_M, 4K context", fontsize=8)

    passes = [1, 2, 3]
    main_kv = [80.0, 88.0, 96.0]
    indexer = [20.0, 22.0, 24.0]
    recurrent = [63.09, 69.38, 75.66]
    bottom = np.zeros(3)
    for values, label, color in ((main_kv, "QSA main KV", QSA),
                                 (indexer, "QSA indexer", "#e8b48a"),
                                 (recurrent, "GDN state", GDN)):
        right.bar([f"{p}×" for p in passes], values, 0.5, bottom=bottom,
                  color=color, label=label)
        bottom += np.array(values)
    for index, total in enumerate(bottom):
        right.text(index, total + 3, f"{total:.1f}", ha="center", fontsize=7)
    right.set_ylim(0, 240)
    right.set_ylabel("cached state (MiB)")
    right.set_title("(b) cached state at context 4096", fontsize=8)
    right.legend(frameon=False, fontsize=6.4, loc="upper left")

    figure.tight_layout()
    figure.savefig(HERE / "fig3-runtime-cost.png")
    plt.close(figure)


def figure_gpqa():
    figure, axis = plt.subplots(figsize=(4.4, 1.9))
    labels = ["both correct", "only 1×", "only 2×", "both wrong"]
    values = [46, 35, 19, 98]
    colors = ["#7f8c8d", "#2e86c1", "#c0392b", "#d5d8dc"]
    axis.bar(labels, values, color=colors, width=0.55)
    for index, value in enumerate(values):
        axis.text(index, value + 2, str(value), ha="center", fontsize=7.5)
    axis.set_ylim(0, 112)
    axis.set_ylabel("GPQA items / 198")
    figure.tight_layout()
    figure.savefig(HERE / "fig4-gpqa-paired.png")
    plt.close(figure)


def figure_image_probes():
    from PIL import Image, ImageDraw, ImageFont
    smoke = Path("D:/train/runs/qwen4-image-smoke/assets")
    panels = []
    try:
        digits = Image.open(smoke / "digits.png").convert("RGB")
        shapes = Image.open(smoke / "shapes.png").convert("RGB")
        alt = Image.open(smoke / "digits_alt.png").convert("RGB")
        panels = [
            (digits, "answer: 42"),
            (alt, "answer: 31 (expected 37)"),
            (shapes, "answer: red circle, blue square, green triangle"),
        ]
        text = None
        for candidate in ("C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf"):
            try:
                font = ImageFont.truetype(candidate, 140)
                break
            except OSError:
                font = None
        if font is not None:
            text = Image.new("RGB", (800, 300), "white")
            ImageDraw.Draw(text).text((40, 60), "QWEN4 37", font=font, fill="black")
            panels.append((text, "answer: QWEN4 37"))
    except OSError:
        pass
    if not panels:
        return
    figure, axes = plt.subplots(2, 2, figsize=(6.2, 2.7))
    for axis, (image, caption) in zip(axes.flat, panels):
        axis.imshow(image)
        axis.set_title(caption, fontsize=6.2, pad=1.5)
        axis.axis("off")
    for axis in axes.flat[len(panels):]:
        axis.axis("off")
    figure.tight_layout(h_pad=0.2, w_pad=0.2)
    figure.savefig(HERE / "fig5-image-probes.png")
    plt.close(figure)


if __name__ == "__main__":
    figure_qwen4_architecture()
    figure_slh_results()
    figure_runtime_cost()
    figure_gpqa()
    figure_image_probes()
    print("figures written to", HERE)
