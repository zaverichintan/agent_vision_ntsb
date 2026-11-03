"""Build a held-out router test set: eval/datasets/router_holdout.jsonl
(+ images in artifacts/eval/router_holdout/).

    python scripts/parse_data.py && python scripts/build_router_holdout.py

The router v1 thresholds were chosen by looking at eval/datasets/router.jsonl, so that set no longer
gives an unbiased number for v1. This set was built after the thresholds were fixed, from variants the
router set does not contain:
- drawings: every drawing page as JPEG at other resolutions and qualities (router set: 100 dpi, quality 40)
- text pages: report pages without figures that the router set left out, at other resolutions
- photos: every report figure re-compressed and downscaled
It is still built from the same 14 PDFs, so it tests robustness to resolution and compression,
not to new kinds of documents.
"""
import json
import sys
from pathlib import Path

import pymupdf

PARSED = Path("artifacts/parsed")
DERIVED = Path("artifacts/eval/router_holdout")
OUT = Path("eval/datasets/router_holdout.jsonl")

DRAWING_VARIANTS = [(72, 30), (150, 60), (200, 85)]   # (dpi, JPEG quality)
TEXT_PAGE_DPI = [90, 150]
PHOTO_VARIANTS = [(0.5, 30)]                          # (scale, JPEG quality)


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    cases = []
    for pdf in sorted(Path("data/drawings").glob("*.pdf")):
        doc = pymupdf.open(pdf)
        for i, page in enumerate(doc):
            for dpi, q in DRAWING_VARIANTS:
                f = DERIVED / f"{pdf.stem}_p{i + 1}_{dpi}dpi_q{q}.jpg"
                page.get_pixmap(dpi=dpi).save(f, jpg_quality=q)
                cases.append({"id": f"drawing_{pdf.stem}_p{i + 1}_{dpi}_{q}", "text": None, "file": str(f),
                              "expected": "drawing", "tags": ["drawing_jpeg", f"dpi{dpi}"]})

    for report in sorted(Path("data/reports").glob("*.pdf")):
        parsed = json.loads((PARSED / report.stem / "doc.json").read_text())
        doc = pymupdf.open(report)
        text_pages = [p["page"] for p in parsed["pages"]
                      if p["n_images"] == 0 and len(p["text"].split()) > 150]
        for page_no in text_pages[3:]:        # the router set used the first 3 of each report
            for dpi in TEXT_PAGE_DPI:
                f = DERIVED / f"{report.stem}_textpage_p{page_no:03d}_{dpi}dpi.png"
                doc[page_no - 1].get_pixmap(dpi=dpi).save(f)
                cases.append({"id": f"textpage_{report.stem}_p{page_no:03d}_{dpi}", "text": None,
                              "file": str(f), "expected": "out_of_scope",
                              "tags": ["text_page_image", f"dpi{dpi}"]})
        for fig in parsed["figures"]:
            src = pymupdf.Pixmap(fig["image_path"])
            for scale, q in PHOTO_VARIANTS:
                if src.alpha:
                    src = pymupdf.Pixmap(src, 0)
                small = pymupdf.Pixmap(src, max(1, int(src.w * scale)), max(1, int(src.h * scale)), None)
                f = DERIVED / f"{report.stem}_fig{fig['figure_no']:02d}_s{int(scale * 100)}_q{q}.jpg"
                small.save(f, jpg_quality=q)
                cases.append({"id": f"photo_{report.stem}_fig{fig['figure_no']:02d}", "text": None,
                              "file": str(f), "expected": "damage_photo", "tags": ["report_figure"]})

    OUT.write_text("".join(json.dumps(c) + "\n" for c in cases))
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["expected"]] = counts.get(c["expected"], 0) + 1
    print(f"{len(cases)} cases -> {OUT}: {counts}")


if __name__ == "__main__":
    sys.exit(main())
