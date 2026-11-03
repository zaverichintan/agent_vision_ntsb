"""Parse PDFs into page structure, text and (for reports) figure crops.

Only reads facts that are in the file. It does not decide what kind of document it is;
that is the router's job. The structural counts are kept so the router can use them.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel

CAPTION_RE = re.compile(r"^\s*Figure\s+(\d+)\.", re.IGNORECASE)


class TextLine(BaseModel):
    text: str
    bbox: tuple[float, float, float, float]
    direction: tuple[float, float]  # (1, 0) = horizontal; other values = rotated text


class PageInfo(BaseModel):
    page: int  # 1-based
    width: float
    height: float
    rotation: int
    n_vector_paths: int
    n_text_spans: int
    n_images: int
    image_cover: float  # share of the page area covered by raster images
    text: str
    lines: list[TextLine]


class Figure(BaseModel):
    figure_no: int
    page: int
    caption: str
    bbox: tuple[float, float, float, float]
    image_path: str | None = None


class ParsedDoc(BaseModel):
    doc_id: str
    source_path: str
    sha256: str  # content hash: lets bulk ingestion skip files it has already processed
    n_pages: int
    pages: list[PageInfo]
    figures: list[Figure] = []


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _page_info(page: pymupdf.Page) -> PageInfo:
    blocks = page.get_text("dict")["blocks"]
    lines: list[TextLine] = []
    n_spans = 0
    for b in blocks:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            spans = [s["text"] for s in ln["spans"] if s["text"].strip()]
            n_spans += len(spans)
            if spans:
                lines.append(TextLine(text="".join(spans).strip(), bbox=tuple(ln["bbox"]),
                                      direction=(round(ln["dir"][0], 3), round(ln["dir"][1], 3))))
    images = page.get_image_info()
    page_area = page.rect.width * page.rect.height
    img_area = sum(pymupdf.Rect(i["bbox"]).get_area() for i in images)
    return PageInfo(
        page=page.number + 1,
        width=page.rect.width,
        height=page.rect.height,
        rotation=page.rotation,
        n_vector_paths=len(page.get_drawings()),
        n_text_spans=n_spans,
        n_images=len(images),
        image_cover=round(min(img_area / page_area, 1.0), 3) if page_area else 0.0,
        text=page.get_text("text", sort=True),
        lines=lines,
    )


def _union(rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    region = pymupdf.Rect(rects[0])
    for r in rects[1:]:
        region |= r
    return region


def _caption_distance(img: pymupdf.Rect, cap: pymupdf.Rect) -> float:
    """Vertical distance from an image to a caption; lower = more likely its caption."""
    if cap.y0 <= img.y1 and cap.y1 >= img.y0:  # level with the image: a side caption
        return 0.0
    if cap.y0 >= img.y1:  # below the image: the usual layout
        return cap.y0 - img.y1
    return 10_000 + img.y0 - cap.y1  # above the image: only if nothing else fits


def _figures_on_page(page: pymupdf.Page) -> list[Figure]:
    """Cut each "Figure N." caption's image region out of the page.

    One figure is often split into many image pieces, so we take the union of the pieces.
    Measured on the 3 reports: 34 caption pages hold one figure, 10 hold two.
    - One caption: the figure is every image on the page. This also covers captions that
      sit beside the photo and zoomed insets below the caption (18-061, page 11).
    - Several captions: an image belongs to the caption level with it (side caption, as in
      18-061 page 12), else the nearest caption below it, else the nearest caption above it.
    """
    captions = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        text = " ".join(s["text"] for ln in b["lines"] for s in ln["spans"]).strip()
        m = CAPTION_RE.match(text)
        if m:
            captions.append((int(m.group(1)), " ".join(text.split()), pymupdf.Rect(b["bbox"])))
    captions.sort(key=lambda c: c[2].y0)
    if not captions:  # images without a caption on this page are not treated as a figure
        return []

    images = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    groups: list[list[pymupdf.Rect]] = [[] for _ in captions]
    for r in images:
        best = 0 if len(captions) == 1 else min(range(len(captions)),
                                                 key=lambda i: _caption_distance(r, captions[i][2]))
        groups[best].append(r)

    figures, top = [], page.rect.y0
    for (no, caption, cap_rect), group in zip(captions, groups):
        # no raster image for this caption: keep the band above it (e.g. a vector chart)
        region = _union(group) if group else pymupdf.Rect(page.rect.x0, top, page.rect.x1, cap_rect.y0)
        figures.append(Figure(figure_no=no, page=page.number + 1, caption=caption, bbox=tuple(region)))
        top = cap_rect.y1
    return figures


def parse_pdf(path: Path, *, with_figures: bool = False) -> ParsedDoc:
    doc = pymupdf.open(path)
    pages = [_page_info(p) for p in doc]
    figures = [f for p in doc for f in _figures_on_page(p)] if with_figures else []
    return ParsedDoc(doc_id=path.stem, source_path=str(path), sha256=sha256_of(path),
                     n_pages=doc.page_count, pages=pages, figures=figures)


def render_pages(path: Path, out_dir: Path, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for page in pymupdf.open(path):
        p = out_dir / f"p{page.number + 1:03d}.png"
        page.get_pixmap(dpi=dpi).save(p)
        out.append(p)
    return out


def save_figures(path: Path, figures: list[Figure], out_dir: Path, dpi: int = 150) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(path)
    for f in figures:
        p = out_dir / f"fig{f.figure_no:02d}_p{f.page:03d}.png"
        doc[f.page - 1].get_pixmap(dpi=dpi, clip=pymupdf.Rect(f.bbox)).save(p)
        f.image_path = str(p)
