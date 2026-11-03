"""Read every value on a technical drawing with a local vision model.

v0 pipeline, per page:
1. Cut the page into overlapping square tiles, each rendered at exactly 1000 x 1000 px
   (a 400 pt tile at 180 dpi), so the model's box coordinates are plain pixels.
2. Ask the model for every annotation in the tile as JSON (schema-constrained), with a box.
3. Keep a value only if its box centre lies in the tile's own core area. Cores split each
   overlap in half, so every point of the page belongs to exactly one tile: a value seen by
   two tiles is kept once, while two identical values in different places are both kept.
   The overlap (~200 pt) is wider than an annotation, so the owning tile sees it whole.
4. Normalise: fill lower/upper limits from nominal and deviations, fix deviation signs.

Measured before building this (NOTES): box centres land within ~10-50 pt of the truth.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import pymupdf

from .drawing_schema import GROUP, Characteristic, DrawingExtraction, DrawingValue, Kind
from .llm import OllamaClient

PROMPT_VERSION = "p2"  # p1: caps list/string length (p0 looped); p2: shorter text fields

PROMPT = """This image is a 1000 x 1000 pixel crop of a mechanical engineering drawing (ASME GD&T).
List EVERY annotation value you can read in it:
- sizes: diameters (Ø), spherical diameters (SØ), radii (R, CR, SR), linear dimensions, angles,
  counterbore (⌴) and depth (↧) values, with their tolerances
- GD&T feature control frames: one value per frame row (characteristic, tolerance, datum letters)
- datum feature letters (A, B, C ...), datum targets (J1, G1 ...), and letters marking the ends of a
  "between" zone (A↔B)
- slope and conical taper ratios, notes, and title-block text

For each value give:
- raw: the text exactly as printed
- kind: one of {kinds}
- bbox_2d: [x1, y1, x2, y2] pixel box of the annotation in this image
- count: the number of places if printed (4X -> 4, 2 SURFACES -> 2)
- nominal, plus, minus: the size and its deviations as numbers (±.02 -> plus 0.02, minus -0.02;
  +0.05/-0.10 -> plus 0.05, minus -0.10). For a limit pair like 35.2/34.8 give lower and upper.
- characteristic (frames only): one of {chars}; tolerance: the tolerance number;
  datums: the datum letters in order
- modifiers: any of diameter_zone, spherical_diameter_zone, MMC, LMC, spherical, controlled_radius,
  reference, counterbore, depth, all_around, individually, composite_upper, composite_lower,
  "between X and Y"
- label: the letter(s) of a datum feature, datum target or between-point label
- belongs_to: the feature it applies to, in a few words
- meaning: what it means, in one short sentence (max 15 words)

Skip any annotation that is cut off at the image border. Do not invent values."""

# v1: what the symbols look like; v0 got the frame characteristic right only 25 % of the time on FTC-06
SYMBOL_GUIDE = """
GD&T symbol guide (the first box of a feature control frame):
  parallelogram = flatness | straight line = straightness | circle = circularity |
  circle between two slanted lines = cylindricity | closed half-circle = profile_of_a_surface |
  open arc = profile_of_a_line | upside-down T = perpendicularity | two slanted parallel lines =
  parallelism | angle mark = angularity | circle with a cross = position |
  concentric circles = concentricity | three stacked lines = symmetry | one arrow = circular_runout |
  two arrows = total_runout
Size symbols: Ø diameter, SØ spherical diameter, R radius, CR controlled radius,
⌴ (square bracket) counterbore, ⌵ countersink, ↧ depth, Ⓜ MMC, Ⓛ LMC, (value in brackets) = reference.
One composite frame = one symbol box spanning two rows: give each row as its own value.
Never output a lone modifier or symbol (e.g. "M") as a value: it belongs to the value it is printed in."""

TITLE_RE = re.compile(r"NIST PMI Test Models|Test Case|Includes Atomic|^Rev [A-Z]$"
                      r"|^nist_[a-z]+_\d+_[a-z0-9_]+$|Test Model \d")

TILE_SCHEMA = {
    "type": "object",
    "properties": {"values": {"type": "array", "maxItems": 40, "items": {
        "type": "object",
        "properties": {
            "raw": {"type": "string", "maxLength": 200},
            "kind": {"type": "string", "enum": list(get_args(Kind))},
            "bbox_2d": {"type": "array", "items": {"type": "number"}},
            "count": {"type": "integer"},
            "nominal": {"type": "number"}, "plus": {"type": "number"}, "minus": {"type": "number"},
            "lower": {"type": "number"}, "upper": {"type": "number"},
            "characteristic": {"type": "string", "enum": list(get_args(Characteristic))},
            "tolerance": {"type": "number"},
            "datums": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 4}},
            "modifiers": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 30}},
            "label": {"type": "string", "maxLength": 10},
            "belongs_to": {"type": "string", "maxLength": 80},
            "meaning": {"type": "string", "maxLength": 120},
        },
        "required": ["raw", "kind", "bbox_2d"],
    }}},
    "required": ["values"],
}


def parse_values(text: str) -> tuple[list[dict], bool]:
    """Values from the model's JSON. If the answer was cut off at the token limit, keep every
    complete value before the cut instead of losing the whole tile. Returns (values, truncated)."""
    try:
        return json.loads(text).get("values", []), False
    except json.JSONDecodeError:
        pass
    start = text.find("[")
    values, dec, i = [], json.JSONDecoder(), start + 1
    while start >= 0:
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        try:
            v, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        if isinstance(v, dict):
            values.append(v)
    return values, True


@dataclass
class Tile:
    page: int
    rect: pymupdf.Rect   # area rendered, page points
    core: pymupdf.Rect   # area this tile owns, page points


def _axis(length: float, tile: float, min_overlap: float) -> list[tuple[float, float, float]]:
    """Tile starts along one axis, with the core interval each tile owns."""
    if length <= tile:
        return [(0.0, 0.0, length)]
    n = math.ceil((length - min_overlap) / (tile - min_overlap))
    starts = [i * (length - tile) / (n - 1) for i in range(n)]
    bounds = [0.0] + [(starts[i + 1] + starts[i] + tile) / 2 for i in range(n - 1)] + [length]
    return [(s, bounds[i], bounds[i + 1]) for i, s in enumerate(starts)]


def tile_grid(page_no: int, page_rect: pymupdf.Rect, tile_pt: float, min_overlap: float) -> list[Tile]:
    tiles = []
    for y, cy0, cy1 in _axis(page_rect.height, tile_pt, min_overlap):
        for x, cx0, cx1 in _axis(page_rect.width, tile_pt, min_overlap):
            rect = pymupdf.Rect(x, y, min(x + tile_pt, page_rect.width), min(y + tile_pt, page_rect.height))
            tiles.append(Tile(page_no, rect, pymupdf.Rect(cx0, cy0, cx1, cy1)))
    return tiles


def normalise(v: dict) -> dict:
    """Make the numbers consistent: deviations below nominal are negative, limits always filled."""
    if v.get("minus") is not None and v["minus"] > 0:
        v["minus"] = -v["minus"]
    if v.get("plus") is not None and v.get("minus") is None and "±" in v.get("raw", ""):
        v["minus"] = -v["plus"]
    if v.get("nominal") is not None and v.get("plus") is not None and v.get("minus") is not None:
        if v.get("upper") is None:
            v["upper"] = round(v["nominal"] + v["plus"], 6)
        if v.get("lower") is None:
            v["lower"] = round(v["nominal"] + v["minus"], 6)
    if v.get("lower") is not None and v.get("upper") is not None and v["lower"] > v["upper"]:
        v["lower"], v["upper"] = v["upper"], v["lower"]
    return v


def text_layer_values(page: pymupdf.Page) -> list[dict]:
    """Notes and title blocks from the PDF text layer: exact text, no reading errors.

    Only straight text (horizontal or vertical on the sheet) of 4+ characters is used, so the
    rotated annotation text of AutoCAD exports (FTC-07) is left to the vision model. Lines are
    joined into paragraphs: a line joins the previous one when it sits right below it, is
    roughly left-aligned with it, and does not start a new numbered note.
    """
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            text = "".join(s["text"] for s in ln["spans"]).strip()
            dx, dy = ln["dir"]
            if len(text) < 4 or not re.search(r"[A-Za-z]", text) or min(abs(dx), abs(dy)) > 0.01:
                continue
            r = pymupdf.Rect(ln["bbox"]) * page.rotation_matrix  # to sheet coordinates
            r.normalize()
            lines.append((r, text))
    lines.sort(key=lambda x: (round(x[0].y0), x[0].x0))
    paras: list[list] = []
    for r, text in lines:
        if paras:
            pr, ptext = paras[-1]
            h = pr.height / max(1, ptext.count("\n") + 1)
            aligned = abs(r.x0 - pr.x0) < 20
            joins = (0 <= r.y0 - pr.y1 < 1.2 * h and aligned
                     and not re.match(r"^\d+\.", text) and not TITLE_RE.search(text))
            if joins or (ptext.endswith(":") and aligned and 0 <= r.y0 - pr.y1 < 2 * h):
                paras[-1] = [pr | r, ptext + "\n" + text]
                continue
        paras.append([r, text])
    out = []
    for r, text in paras:
        raw = " ".join(text.split())
        out.append({"raw": raw, "kind": "title_block" if TITLE_RE.search(raw) else "note",
                    "bbox": [round(c, 1) for c in r], "belongs_to": "sheet text", "meaning": "",
                    "modifiers": ["from_text_layer"]})
    return out


def merge_fragments(values: list[DrawingValue], near_pt: float = 30) -> tuple[list[DrawingValue], int]:
    """Drop fragments and near-duplicates that the tile overlap or a split callout produced.

    - a size or frame with no number in it (e.g. "M" from "Ø.02Ⓜ") is a fragment
    - a value whose text is contained in a nearby value of the same group is a fragment
    - the same text twice within near_pt is a duplicate
    """
    from .evals.drawing_eval import norm_text  # one normalisation for merge and scoring

    def centre(v):
        return ((v.bbox[0] + v.bbox[2]) / 2, (v.bbox[1] + v.bbox[3]) / 2) if v.bbox else None

    drop = set()
    for i, v in enumerate(values):
        if GROUP[v.kind] in ("size", "frame") and not re.search(r"\d", v.raw):
            drop.add(i)
    for i, a in enumerate(values):
        for j, b in enumerate(values):
            if i >= j or i in drop or j in drop or a.page != b.page or GROUP[a.kind] != GROUP[b.kind]:
                continue
            ca, cb = centre(a), centre(b)
            if not ca or not cb or math.dist(ca, cb) > near_pt:
                continue
            na, nb = norm_text(a.raw), norm_text(b.raw)
            if na == nb or na in nb:
                drop.add(i)
            elif nb in na:
                drop.add(j)
    return [v for i, v in enumerate(values) if i not in drop], len(drop)


class TileExtractor:
    component = "drawing_extractor"

    def __init__(self, version: str, model: str, tile_pt: float = 400, min_overlap: float = 150,
                 text_layer: bool = False, merge: bool = False, symbol_guide: bool = False,
                 client: OllamaClient | None = None):
        self.version, self.model = version, model
        # v1 switches, each measurable on its own
        self.text_layer, self.merge, self.symbol_guide = text_layer, merge, symbol_guide
        self.tile_pt, self.min_overlap = tile_pt, min_overlap
        self.dpi = round(1000 * 72 / tile_pt)  # 1000 px per tile side (PyMuPDF wants an int)
        self.client = client or OllamaClient()

    def describe(self) -> dict:
        return {"version": self.version, "prompt_version": PROMPT_VERSION, "tile_pt": self.tile_pt,
                "text_layer": self.text_layer, "merge": self.merge, "symbol_guide": self.symbol_guide,
                "min_overlap_pt": self.min_overlap, **self.client.describe(self.model)}

    def extract(self, pdf: Path) -> tuple[DrawingExtraction, list[dict]]:
        """Returns the extraction and one record per model call (for tracing)."""
        doc = pymupdf.open(pdf)
        prompt = PROMPT.format(kinds=", ".join(get_args(Kind)), chars=", ".join(get_args(Characteristic)))
        if self.symbol_guide:
            prompt += SYMBOL_GUIDE
        values, calls = [], []
        for page in doc:
            sheet_text = text_layer_values(page) if self.text_layer else []
            for tv in sheet_text:
                vid = f"p{page.number + 1}_{len(values) + 1:03d}"
                values.append(DrawingValue(id=vid, page=page.number + 1, **tv))
            for i, tile in enumerate(tile_grid(page.number + 1, page.rect, self.tile_pt, self.min_overlap)):
                pix = page.get_pixmap(dpi=self.dpi, clip=tile.rect)
                res = self.client.generate(self.model, prompt, images=[pix.tobytes("png")],
                                           schema=TILE_SCHEMA, options={"num_predict": 4096})
                call = {"page": tile.page, "tile": i, "rect": [round(c) for c in tile.rect],
                        "latency_s": res.latency_s, "cache_hit": res.cache_hit,
                        "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
                        "returned": 0, "kept": 0, "truncated": False, "error": None}
                raw_values, call["truncated"] = parse_values(res.text)
                call["returned"] = len(raw_values)
                sx, sy = tile.rect.width / pix.width, tile.rect.height / pix.height
                for rv in raw_values:
                    b = rv.pop("bbox_2d", None)
                    if b and len(b) == 4:
                        box = [tile.rect.x0 + b[0] * sx, tile.rect.y0 + b[1] * sy,
                               tile.rect.x0 + b[2] * sx, tile.rect.y0 + b[3] * sy]
                        centre = pymupdf.Point((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                        if not tile.core.contains(centre):
                            continue  # another tile owns this spot
                        rv["bbox"] = [round(c, 1) for c in box]
                    call["kept"] += 1
                    rv = normalise({k: x for k, x in rv.items() if x not in (None, "", [])})
                    if sheet_text and GROUP.get(rv.get("kind")) == "text":
                        continue  # the text layer already gave this page's notes and title block exactly
                    try:
                        values.append(DrawingValue(id=f"p{tile.page}_{len(values) + 1:03d}", page=tile.page,
                                                   belongs_to=rv.pop("belongs_to", ""),
                                                   meaning=rv.pop("meaning", ""), **rv))
                    except Exception as e:  # a malformed value is dropped, and counted
                        call["error"] = f"dropped invalid value: {e.__class__.__name__}"
                calls.append(call)
        merged = 0
        if self.merge:
            values, merged = merge_fragments(values)
        calls.append({"step": "post", "merged_away": merged})
        units = next((v.raw.upper().split("UNITS:")[1].strip(" .")
                      for v in values if "UNITS:" in v.raw.upper()), "not stated")
        return DrawingExtraction(drawing_id=pdf.stem, units=units, values=values), calls
