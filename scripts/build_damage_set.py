"""Build the damage-photo test set: eval/datasets/damage.jsonl (+ images in artifacts/eval/damage/).

    python scripts/parse_data.py && python scripts/build_damage_set.py

Labels come from the figure captions and report findings (see the table in each commit/NOTES):
fatigue = 18-061 fracture/fatigue views, overstress = 24-013 fracture views,
heat_damage = 16-006 photos of the heat-damaged controls, none = new spar pieces and
cross-sections (nothing wrong to find). Figures without visible failure are left out.

Each image is altered (centre crop 85 %, max 800 px, JPEG quality 70) so it is not the exact
file the reports contain. They still show the same parts: results measure diagnosis on
known parts, not on new ones.
"""
import json
from pathlib import Path

import pymupdf

LABELS = {
    "ntsb_18-061": {"fatigue": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 19, 20],
                    "none": [26, 28, 29]},
    "ntsb_24-013": {"overstress": [2, 3, 4, 5]},
    "ntsb_16-006": {"heat_damage": [1, 2, 5, 6, 8]},
}
OUT_DIR = Path("artifacts/eval/damage")
OUT = Path("eval/datasets/damage.jsonl")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    for report, by_label in LABELS.items():
        doc_json = json.loads(Path(f"artifacts/parsed/{report}/doc.json").read_text())
        figs = {f["figure_no"]: f for f in doc_json["figures"]}
        for label, numbers in by_label.items():
            for n in numbers:
                f = figs[n]
                pix = pymupdf.Pixmap(f["image_path"])
                if pix.alpha:
                    pix = pymupdf.Pixmap(pix, 0)
                w, h = pix.width, pix.height
                doc = pymupdf.open()
                page = doc.new_page(width=w * 0.85, height=h * 0.85)
                page.insert_image(pymupdf.Rect(-w * 0.075, -h * 0.075, w * 0.925, h * 0.925), pixmap=pix)
                scale = min(1.0, 800 / max(page.rect.width, page.rect.height))
                out = OUT_DIR / f"{report}_fig{n:02d}.jpg"
                page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(out, jpg_quality=70)
                caption = f["caption"].lower()
                if " sem " in f" {caption} ":
                    sub = "sem"
                elif "macrograph" in caption or "micrograph" in caption:
                    sub = "micrograph"
                else:
                    sub = "photo"
                cases.append({"id": f"{report}_fig{n:02d}", "file": str(out), "expected_mode": label,
                              "report": report if label != "none" else None, "tags": [label, sub]})
    OUT.write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{len(cases)} cases -> {OUT}")


if __name__ == "__main__":
    main()
