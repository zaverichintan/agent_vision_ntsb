"""Decide which case a request is: question, damage photo, drawing, or out of scope.

The user never says what they want, so the attachment decides. Text sent with a file does
not change the route (README item 3: a drawing gets JSON "instead of explaining").
Text alone always goes to question answering, which abstains if the reports don't cover it.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
import pymupdf
from pydantic import BaseModel

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


class Route(str, Enum):
    QUESTION = "question"
    DAMAGE_PHOTO = "damage_photo"
    DRAWING = "drawing"
    OUT_OF_SCOPE = "out_of_scope"


class RouteDecision(BaseModel):
    route: Route
    confidence: float  # heuristic in v0, not calibrated
    reason: str
    features: dict = {}


def _pixmap_to_rgb(pix: pymupdf.Pixmap, max_pixels: int = 250_000) -> np.ndarray:
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n < 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    step = max(1, int((pix.h * pix.w / max_pixels) ** 0.5))  # subsample: cost stays flat for large images
    return a[::step, ::step]


def top_colour_share(rgb: np.ndarray, levels: int, k: int) -> float:
    """Share of pixels covered by the k most common colours after quantising to `levels` per channel.

    Rendered drawings are a few flat colours (paper, fill, lines, text), so the share is high.
    Photos, radiographs and SEM images have continuous tones, so it is lower.
    """
    q = (rgb // (256 // levels)).reshape(-1, 3).astype(np.int64)
    keys = (q[:, 0] * levels + q[:, 1]) * levels + q[:, 2]
    counts = np.sort(np.bincount(keys))[::-1]
    return float(counts[:k].sum() / counts.sum())


class RulesRouter:
    """v0: rules only, no model. Cheap enough to run on every file at any scale.

    Thresholds were measured on the 14 PDFs here (see NOTES):
    - drawing pages have 394-5,319 vector paths and no raster images; report pages have <= 46 paths
    - top-4 colour share (64 levels): drawing pages >= 0.91, report figures <= 0.72
    """

    component = "router"

    def __init__(self, version: str = "v0_rules", levels: int = 64, k: int = 4, threshold: float = 0.81,
                 min_drawing_paths: int = 300, max_pages_checked: int = 5):
        self.version = version
        self.levels, self.k, self.threshold = levels, k, threshold
        self.min_drawing_paths = min_drawing_paths
        self.max_pages_checked = max_pages_checked

    def route(self, text: str | None, file: Path | None) -> RouteDecision:
        if file is None:
            if text and text.strip():
                return RouteDecision(route=Route.QUESTION, confidence=1.0, reason="text only, no attachment")
            return RouteDecision(route=Route.OUT_OF_SCOPE, confidence=1.0, reason="empty request")
        ext = file.suffix.lower()
        if ext == ".pdf":
            return self._route_pdf(file)
        if ext in IMAGE_EXTENSIONS:
            return self._route_image_array(_pixmap_to_rgb(pymupdf.Pixmap(str(file))), source="image file")
        return RouteDecision(route=Route.OUT_OF_SCOPE, confidence=1.0, reason=f"unsupported file type {ext}")

    def _route_image_array(self, rgb: np.ndarray, source: str) -> RouteDecision:
        share = top_colour_share(rgb, self.levels, self.k)
        is_drawing = share >= self.threshold
        margin = abs(share - self.threshold)
        verdict = ">= {t} -> flat colours" if is_drawing else "< {t} -> continuous tones"
        return RouteDecision(
            route=Route.DRAWING if is_drawing else Route.DAMAGE_PHOTO,
            confidence=round(min(1.0, 0.5 + margin * 2.5), 3),
            reason=f"{source}: top-{self.k} colour share {share:.3f} {verdict.format(t=self.threshold)}",
            features={"top_colour_share": round(share, 4)},
        )

    def _route_pdf(self, file: Path) -> RouteDecision:
        doc = pymupdf.open(file)
        pages = [doc[i] for i in range(min(doc.page_count, self.max_pages_checked))]
        paths = [len(p.get_drawings()) for p in pages]
        cover = [min(1.0, sum(pymupdf.Rect(i["bbox"]).get_area() for i in p.get_image_info())
                     / p.rect.get_area()) for p in pages]
        words = [len(p.get_text("words")) for p in pages]
        feats = {"pages": doc.page_count, "median_paths": float(np.median(paths)),
                 "max_image_cover": round(max(cover), 3), "median_words": float(np.median(words))}

        if feats["median_paths"] >= self.min_drawing_paths and feats["max_image_cover"] < 0.05:
            reason = f"vector PDF: median {feats['median_paths']:.0f} paths/page, no raster images"
            return RouteDecision(route=Route.DRAWING, confidence=0.95, features=feats, reason=reason)
        if doc.page_count <= 2 and feats["max_image_cover"] >= 0.5 and feats["median_words"] < 80:
            # a photo or a scan saved as PDF: decide on the rendered page, like an image upload
            page = pages[int(np.argmax(cover))]
            d = self._route_image_array(_pixmap_to_rgb(page.get_pixmap(dpi=100)), source="image-only PDF")
            d.features.update(feats)
            return d
        return RouteDecision(route=Route.OUT_OF_SCOPE, confidence=0.8, features=feats,
                             reason="text document: not a drawing and not a single photo")
