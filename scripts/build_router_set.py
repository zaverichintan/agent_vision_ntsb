"""Build the router test set: eval/datasets/router.jsonl (+ derived images in artifacts/eval/router/).

    python scripts/parse_data.py && python scripts/build_router_set.py

The correct route of every case is known from where the file came from, so no hand-labelling
is needed. Hard cases are included on purpose: radiographs and SEM images (greyscale, high
contrast), drawings saved as low-quality JPEG (compression adds colours), and images of plain
text pages (few colours, like a drawing, but out of scope).
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PARSED = Path("artifacts/parsed")
DERIVED = Path("artifacts/eval/router")
OUT = Path("eval/datasets/router.jsonl")

# Text-only requests. Written by hand to look like real user questions.
QUESTIONS = [
    "Why did the left wing main spar fracture on the Piper PA-28R?",
    "What caused the fuel servo throttle arm to break?",
    "Was there any evidence of preexisting cracks on the throttle arm?",
    "How many landing cycles did the spar have at the time of the accident?",
    "What does birdcage deformation of a control cable indicate?",
    "Were the throttle and mixture controls damaged by fire?",
    "What material is the main spar made of?",
    "How do you recognise fatigue on a fracture surface?",
    "What should be inspected on wing spar attachment bolt holes?",
    "What does a position tolerance of 0.75 relative to datums A, B and C mean?",
    "what is overstress",
    "Summarise the findings of report 18-061.",
]

# Text sent together with a file: the file still decides the route.
WITH_TEXT = [
    "We found this part after the incident, what went wrong?",
    "Can you check this?",
    "What is this?",
]


def figure_subtype(caption: str) -> str:
    c = caption.lower()
    if "radiograph" in c:
        return "radiograph"
    if re.search(r"\bsem\b", c):
        return "sem"
    return "photo"


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    cases = []

    for i, q in enumerate(QUESTIONS):
        cases.append({"id": f"question_{i:02d}", "text": q, "file": None, "expected": "question",
                      "tags": ["text_only"]})

    for pdf in sorted(Path("data/drawings").glob("*.pdf")):
        cases.append({"id": f"drawing_pdf_{pdf.stem}", "text": None, "file": str(pdf), "expected": "drawing",
                      "tags": ["drawing_pdf"]})
        for png in sorted((PARSED / pdf.stem / "pages").glob("*.png")):
            cases.append({"id": f"drawing_png_{pdf.stem}_{png.stem}", "text": None, "file": str(png),
                          "expected": "drawing", "tags": ["drawing_png"]})
            # same page as a low-quality JPEG at 100 dpi, like an emailed scan
            jpg = DERIVED / f"{pdf.stem}_{png.stem}_q40.jpg"
            pymupdf.open(pdf)[int(png.stem[1:]) - 1].get_pixmap(dpi=100).save(jpg, jpg_quality=40)
            cases.append({"id": f"drawing_jpg_{pdf.stem}_{png.stem}", "text": None, "file": str(jpg),
                          "expected": "drawing", "tags": ["drawing_jpeg", "hard"]})

    for report in sorted(Path("data/reports").glob("*.pdf")):
        doc = json.loads((PARSED / report.stem / "doc.json").read_text())
        for f in doc["figures"]:
            sub = figure_subtype(f["caption"])
            cases.append({"id": f"photo_{report.stem}_fig{f['figure_no']:02d}", "text": None,
                          "file": f["image_path"], "expected": "damage_photo",
                          "tags": ["report_figure", sub] + (["hard"] if sub != "photo" else [])})
        # whole report uploaded as a PDF: a text document, out of scope in v0 (open decision, see NOTES)
        cases.append({"id": f"oos_report_pdf_{report.stem}", "text": None, "file": str(report),
                      "expected": "out_of_scope", "tags": ["report_pdf"]})
        # images of text-only pages (no figures): a photographed document, out of scope
        text_pages = [p["page"] for p in doc["pages"] if p["n_images"] == 0 and len(p["text"].split()) > 150]
        for page_no in text_pages[:3]:
            png = DERIVED / f"{report.stem}_textpage_p{page_no:03d}.png"
            pymupdf.open(report)[page_no - 1].get_pixmap(dpi=120).save(png)
            cases.append({"id": f"oos_textpage_{report.stem}_p{page_no:03d}", "text": None, "file": str(png),
                          "expected": "out_of_scope", "tags": ["text_page_image", "hard"]})

    # a few file + text cases: text must not change the route
    photo = next(c for c in cases if c["expected"] == "damage_photo")
    drawing = next(c for c in cases if c["tags"] == ["drawing_pdf"])
    for i, t in enumerate(WITH_TEXT):
        for base in (photo, drawing):
            cases.append({**base, "id": f"withtext_{i}_{base['id']}", "text": t,
                          "tags": base["tags"] + ["with_text"]})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(c) + "\n" for c in cases))
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["expected"]] = counts.get(c["expected"], 0) + 1
    print(f"{len(cases)} cases -> {OUT}: {counts}")


if __name__ == "__main__":
    sys.exit(main())
