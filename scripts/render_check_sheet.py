"""Draw numbered markers on a drawing for each value in its answer key, to check them by eye.

    python scripts/render_check_sheet.py eval/datasets/drawings/nist_ctc_01_asme1_rd.json

Writes <answer key>_check_p<page>.png next to the answer key.
"""
import json
import sys
from pathlib import Path

import pymupdf

DPI = 110


def main(key_path: Path) -> None:
    key = json.loads(key_path.read_text())
    doc = pymupdf.open(Path("data/drawings") / f"{key['drawing_id']}.pdf")
    scale = DPI / 72
    for page_no in sorted({v["page"] for v in key["values"]}):
        pix = doc[page_no - 1].get_pixmap(dpi=DPI)
        # draw on a fresh page holding the rendered image, so page rotation doesn't matter
        out = pymupdf.open()
        page = out.new_page(width=pix.width, height=pix.height)
        page.insert_image(page.rect, pixmap=pix)
        for v in key["values"]:
            if v["page"] != page_no or "approx_xy" not in v:
                continue
            x, y = v["approx_xy"][0] * scale, v["approx_xy"][1] * scale
            colour = (0, 0.6, 0) if v.get("verified") else (0.9, 0, 0)
            mx, my = x - 22, y - 22  # marker beside the annotation, not on top of its text
            page.draw_line((mx, my), (x, y), color=colour, width=0.8)
            page.draw_circle((mx, my), 9, color=colour, fill=(1, 1, 1), width=1.5)
            page.insert_text((mx - 6, my + 3.5), v["id"][1:], fontsize=9, color=colour)
        dest = key_path.with_name(f"{key_path.stem}_check_p{page_no}.png")
        page.get_pixmap(dpi=72).save(dest)
        print(dest)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
