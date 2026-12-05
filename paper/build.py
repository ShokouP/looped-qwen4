"""Build the technical report HTML from Markdown and the shared stylesheet."""

from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CSS = (HERE / "style.css").read_text(encoding="utf-8")
BODY = (HERE / "paper.md").read_text(encoding="utf-8")

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Sparse-Loop Hybrid: Technical Report</title>
<style>
{css}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def main():
    html = markdown.markdown(
        BODY,
        extensions=["tables", "fenced_code", "attr_list", "md_in_html"],
        output_format="html5",
    )
    # The title block and abstract are raw HTML; markdown leaves them untouched.
    result = TEMPLATE.format(css=CSS, body=html)
    out = HERE / "paper.html"
    out.write_text(result, encoding="utf-8")
    print(f"wrote {out} ({len(result) // 1024} KiB)")


if __name__ == "__main__":
    main()
