"""Parse every PDF under data/ into artifacts/parsed/<doc_id>/ and print a summary.

    python scripts/parse_data.py [--data data] [--out artifacts/parsed] [--dpi 300]

Drawings: page PNGs at --dpi (input for the vision model) + doc.json.
Reports:  figure crops with captions + doc.json (page text for retrieval).
Output is derived and can be regenerated, so artifacts/ is not committed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent.parsing import parse_pdf, render_pages, save_figures  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/parsed"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    print(f"{'doc':24} {'pages':>5} {'paths':>7} {'spans':>6} {'images':>6} {'chars':>7} {'figs':>4}")
    for folder, is_report in (("drawings", False), ("reports", True)):
        for pdf in sorted((args.data / folder).glob("*.pdf")):
            out = args.out / pdf.stem
            parsed = parse_pdf(pdf, with_figures=is_report)
            if is_report:
                save_figures(pdf, parsed.figures, out / "figures")
            else:
                render_pages(pdf, out / "pages", args.dpi)
            (out / "doc.json").write_text(parsed.model_dump_json(indent=1))
            ps = parsed.pages
            print(f"{pdf.stem:24} {parsed.n_pages:5d} {sum(p.n_vector_paths for p in ps):7d} "
                  f"{sum(p.n_text_spans for p in ps):6d} {sum(p.n_images for p in ps):6d} "
                  f"{sum(len(''.join(p.text.split())) for p in ps):7d} {len(parsed.figures):4d}")


if __name__ == "__main__":
    main()
