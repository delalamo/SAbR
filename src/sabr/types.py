"""Internal result objects and existing tuple-compatible boundary contracts."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.integer[Any]]


class CorrectionStatus(StrEnum):
    """How one deterministic region correction ended."""

    APPLIED = "applied"
    MISSING_ANCHOR = "missing_anchor"
    ANCHORS_OUT_OF_ORDER = "anchors_out_of_order"
    TOO_FEW_RESIDUES = "too_few_residues"
    STRUCTURAL_GAP = "structural_gap"


@dataclass(frozen=True, slots=True)
class RegionCorrection:
    """The outcome of correcting one region (CDR1-3 or DE) of one domain.

    ``message`` is the report for this outcome, or None when there is nothing
    to report. ``sabr.corrections.report_correction`` chooses its channel.
    """

    region: str
    status: CorrectionStatus
    message: str | None


@dataclass(frozen=True, slots=True, eq=False)
class AlignmentCandidate:
    """One reference evaluation, with separate ranking and raw model scores.

    Raw assignments use reduced reference columns; corrected assignments use
    full IMGT blocks. A score-only candidate has no raw alignment yet. After
    evaluation, either corrected_alignment (with per-domain corrections) or
    rejection_reason is populated.
    """

    reference_type: str
    reference_positions: tuple[int, ...]
    raw_score: float
    selection_score: float
    raw_alignment: FloatArray | None
    corrected_alignment: IntArray | None = None
    rejection_reason: str | None = None
    corrections: tuple[tuple[RegionCorrection, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.corrected_alignment is not None and (
            self.raw_alignment is None or self.rejection_reason is not None
        ):
            raise ValueError(
                "A corrected alignment requires a raw alignment and no "
                "rejection reason."
            )
        if self.rejection_reason is not None and self.raw_alignment is None:
            raise ValueError("A rejected candidate requires a raw alignment.")
        if self.corrections and self.corrected_alignment is None:
            raise ValueError("Only accepted candidates carry corrections.")


# (binary [query residues, 128 * domains], selected reference, raw soft score).
AlignmentResult = tuple[IntArray, str, float]

# (soft [query residues, reference residues] or None for score-only calls,
#  anchored similarities [query residues, reference residues + 2], raw score).
ReferenceAlignmentResult = tuple[FloatArray | None, FloatArray, float]

# (read-only embeddings [reference residues, 64], absolute IMGT positions).
Reference = tuple[FloatArray, tuple[int, ...]]

# ANARCI's index addresses the padded sequence; deletions consume no residue.
NumberingState = (
    tuple[tuple[int, Literal["m", "i"]], int]
    | tuple[tuple[int, Literal["d"]], None]
)
NumberingStates = tuple[list[NumberingState], int, int]

# (zero-based query row, assigned residue number, insertion code, amino acid).
# Insertion codes may be blank/space and are not restricted to one character.
NumberingRecord = tuple[int, int, str, str]
