"""Output format for drawing extraction.

The answer keys use the same format, so scoring compares like with like.

Every value keeps the text as printed (`raw`) and its parsed parts. Limits (`lower`, `upper`)
are always filled where a size has a tolerance, whatever form it was printed in
(±, +/- deviations or a limit pair), so scoring can compare one canonical form.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal[
    "diameter",               # Ø size with or without tolerance
    "linear_dimension",
    "radius",
    "angle",
    "feature_control_frame",  # GD&T box: characteristic, tolerance, datum references
    "datum_feature",          # a datum letter attached to a feature (A, B, C ...)
    "between_points_label",   # letter marking the end of a "between" zone; not a datum
    "note",
    "title_block",
]

Characteristic = Literal[
    "flatness", "straightness", "circularity", "cylindricity",
    "profile_of_a_line", "profile_of_a_surface",
    "perpendicularity", "parallelism", "angularity",
    "position", "concentricity", "symmetry", "circular_runout", "total_runout",
]


class DrawingValue(BaseModel):
    id: str
    page: int
    raw: str = Field(description="text as printed, e.g. 'Ø20 +0.05/-0.10' or '⌖ 0.75 | A | B | C'")
    kind: Kind
    unit: Literal["mm", "in", "deg"] | None = None
    nominal: float | None = None
    plus: float | None = None    # upper deviation as printed, e.g. +0.05
    minus: float | None = None   # lower deviation as printed, e.g. -0.10
    lower: float | None = None   # lower limit (always filled for toleranced sizes)
    upper: float | None = None   # upper limit
    characteristic: Characteristic | None = None  # feature control frames only
    tolerance: float | None = None                # feature control frames only
    datums: list[str] = []                        # datum references, in order
    modifiers: list[str] = []                     # e.g. "all_around", "between A and B", "MMC"
    label: str | None = None                      # the letter of a datum feature / point label
    belongs_to: str = Field(description="the feature on the drawing the value applies to")
    meaning: str = Field(description="what the value means, in plain language")


class DrawingExtraction(BaseModel):
    drawing_id: str
    units: str
    values: list[DrawingValue]
