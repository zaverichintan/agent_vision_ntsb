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


def grey_flatness(rgb: np.ndarray, levels: int = 8) -> float:
    """Share of pixels in the 2 most common of `levels` grey levels.

    Coarse grey levels ignore the colour noise JPEG adds around lines, which pushes drawings saved
    as JPEG below the colour-share threshold (v0 routed 13 of 30 of them as photos).
    """
    g = rgb.astype(np.float32).mean(axis=2)
    h = np.bincount((g // (256 // levels)).astype(np.int64).ravel(), minlength=levels)
    return float(np.sort(h)[::-1][:2].sum() / g.size)


def ink_pieces_per_100px(rgb: np.ndarray, dark: int = 128, min_ink: float = 0.02) -> float:
    """Median, over rows with ink, of separate dark pieces per 100 px of row.

    A row through a line of text crosses a stroke of almost every letter (about 15 per 100 px here);
    a row through a drawing crosses a few lines (at most about 4), a photo has larger areas.
    """
    ink = rgb.astype(np.float32).mean(axis=2) < dark
    rows = ink[ink.mean(axis=1) >= min_ink]
    if not len(rows):
        return 0.0
    starts = np.count_nonzero(np.diff(rows.astype(np.int8), axis=1) == 1, axis=1)
    return float(np.median(starts) / rows.shape[1] * 100)


class RulesRouter:
    """Rules only, no model: cheap enough to run on every file at any scale.

    Thresholds were measured on the 14 PDFs here (see NOTES):
    - drawing pages have 394-5,319 vector paths and no raster images; report pages have <= 46 paths
    - top-4 colour share (64 levels): drawing pages >= 0.91, report figures <= 0.72
    """

    component = "router"

    def __init__(self, version: str = "v0_rules", levels: int = 64, k: int = 4, threshold: float = 0.81,
                 min_drawing_paths: int = 300, max_pages_checked: int = 5,
                 grey_threshold: float | None = None, grey_min_share: float = 0.5,
                 text_pieces: float | None = None):
        self.version = version
        # v1 switches (None = off, as in v0):
        # grey_threshold: also a drawing if grey flatness >= this AND colour share >= grey_min_share
        #   (JPEG drawings: flatness >= 0.89 with colour share >= 0.73; photos with flatness 0.88
        #   have colour share <= 0.2, so the second condition keeps them out)
        # text_pieces: a flat image with >= this many ink pieces per 100 px is a page of text
        self.grey_threshold, self.grey_min_share = grey_threshold, grey_min_share
        self.text_pieces = text_pieces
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

    def describe(self) -> dict:
        return {"version": self.version, "levels": self.levels, "k": self.k, "threshold": self.threshold,
                "min_drawing_paths": self.min_drawing_paths, "grey_threshold": self.grey_threshold,
                "grey_min_share": self.grey_min_share, "text_pieces": self.text_pieces}

    def _route_image_array(self, rgb: np.ndarray, source: str) -> RouteDecision:
        share = top_colour_share(rgb, self.levels, self.k)
        feats = {"top_colour_share": round(share, 4)}
        is_drawing = share >= self.threshold
        margin = abs(share - self.threshold)
        verdict = ">= {t} -> flat colours" if is_drawing else "< {t} -> continuous tones"
        reason = f"{source}: top-{self.k} colour share {share:.3f} {verdict.format(t=self.threshold)}"
        if self.grey_threshold is not None and not is_drawing:
            flat = grey_flatness(rgb)
            feats["grey_flatness"] = round(flat, 4)
            if flat >= self.grey_threshold and share >= self.grey_min_share:
                is_drawing, margin = True, min(flat - self.grey_threshold, share - self.grey_min_share)
                reason = (f"{source}: grey flatness {flat:.3f} >= {self.grey_threshold} and colour share "
                          f"{share:.3f} >= {self.grey_min_share} -> flat image with JPEG noise")
        if self.text_pieces is not None and is_drawing:
            pieces = ink_pieces_per_100px(rgb)
            feats["ink_pieces_per_100px"] = round(pieces, 2)
            if pieces >= self.text_pieces:
                conf = round(min(1.0, 0.5 + (pieces - self.text_pieces) / 10), 3)
                return RouteDecision(
                    route=Route.OUT_OF_SCOPE, confidence=conf,
                    reason=f"{source}: flat, but {pieces:.1f} ink pieces per 100 px >= {self.text_pieces} "
                           "-> a page of text", features=feats)
        return RouteDecision(
            route=Route.DRAWING if is_drawing else Route.DAMAGE_PHOTO,
            confidence=round(min(1.0, 0.5 + margin * 2.5), 3), reason=reason, features=feats)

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
