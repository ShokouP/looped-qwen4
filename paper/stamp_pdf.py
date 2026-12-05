"""Stamp running headers, page numbers and metadata on the rendered PDF."""

from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "paper.pdf"
OUTPUT = HERE / "paper-stamped.pdf"
MARGIN = 56.7  # 20 mm
HEADER_LEFT = "Sparse-Loop Hybrid - Local-Layer Looping for On-Device Language Models"
HEADER_RIGHT = "Technical Report / December 2026"
FOOTER_LEFT = "Preprint - not peer reviewed"
FOOTER_RIGHT = "github.com/ShokouP/looped-qwen4"
GREY = (0.42, 0.42, 0.42)
RULE = (0.78, 0.78, 0.78)


def text_width(text, size):
    return pymupdf.get_text_length(text, fontname="tiro", fontsize=size)


def main():
    document = pymupdf.open(SOURCE)
    pages = document.page_count
    for index, page in enumerate(document):
        width, height = page.rect.width, page.rect.height
        if index > 0:
            page.insert_text((MARGIN, 31), HEADER_LEFT, fontname="tiro", fontsize=7.3, color=GREY)
            right = width - MARGIN - text_width(HEADER_RIGHT, 7.3)
            page.insert_text((right, 31), HEADER_RIGHT, fontname="tiro", fontsize=7.3, color=GREY)
            page.draw_line(pymupdf.Point(MARGIN, 35.6), pymupdf.Point(width - MARGIN, 35.6),
                           color=RULE, width=0.4)
        page.insert_text((MARGIN, height - 24), FOOTER_LEFT, fontname="tiro", fontsize=7.1, color=GREY)
        label = f"{index + 1} / {pages}"
        centre = (width - text_width(label, 7.6)) / 2
        page.insert_text((centre, height - 24), label, fontname="tiro", fontsize=7.6, color=GREY)
        right = width - MARGIN - text_width(FOOTER_RIGHT, 7.1)
        page.insert_text((right, height - 24), FOOTER_RIGHT, fontname="tiro", fontsize=7.1, color=GREY)
    document.set_metadata({
        "title": "Sparse-Loop Hybrid: Local-Layer Looping from a 4B Training Study to a "
                 "Frozen-Weight 2x/3x Qwen4-35B-A3B Runtime",
        "author": "Yian Wang (Independent Research)",
        "subject": "Technical report: local-layer looping, SLH on Qwen3.5-4B, looped Qwen4-35B-A3B runtime",
        "keywords": "looped transformers, recurrent depth, Gated DeltaNet, sparse attention, "
                    "mixture-of-experts, speculative decoding, vision-language, on-device inference",
        "creator": "report/build.py + headless Chromium print",
        "producer": "PyMuPDF",
    })
    document.save(OUTPUT, garbage=4, deflate=True)
    document.close()
    OUTPUT.replace(SOURCE)
    print(f"stamped {pages} pages -> {SOURCE}")


if __name__ == "__main__":
    main()
