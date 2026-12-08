"""Convert an IMGT alignment into one of ANARCI's numbering schemes."""

import logging
from dataclasses import dataclass

import numpy as np

from sabr import constants
from sabr._anarci.schemes import (
    number_aho,
    number_chothia_heavy,
    number_chothia_light,
    number_imgt,
    number_kabat_heavy,
    number_kabat_light,
    number_martin_heavy,
    number_martin_light,
    number_wolfguy_heavy,
    number_wolfguy_light,
)
from sabr.types import (
    IntArray,
    NumberingRecord,
    NumberingState,
    NumberingStates,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class _DomainAssignment:
    """A domain view with input columns, query rows, and output offset."""

    chain_type: str
    reference_span: tuple[int, int]
    query_span: tuple[int, int] | None
    number_offset: int
    alignment: IntArray


# These are ANARCI's T-cell receptor chain labels. The public SAbR pipeline
# aligns them against K but retains the actual label for numbering. Of the
# vendored ANARCI schemes, only IMGT and AHo define TCR behavior (and AHo needs
# the actual TCR chain label).
_TCR_CHAIN_TYPES = frozenset(constants.TCR_CHAIN_TYPES)


def alignment_to_states(matrix: np.ndarray) -> NumberingStates:
    """Translate a query/reference alignment into ANARCI state records.

    ``matrix`` uses query residues as rows and full-width IMGT positions as
    columns; a value of one assigns that query row to IMGT position
    ``column + 1``.

    ANARCI consumes records shaped like ``((position, state), sequence_index)``
    where ``state`` is ``"m"`` for a match, ``"d"`` for a reference deletion,
    or ``"i"`` for a query insertion. The sequence index is expressed against
    a left-padded sequence: padding makes the first aligned query residue land
    at the zero-based index corresponding to its absolute IMGT position.

    Returns:
        A tuple containing the ordered ANARCI states, the number of leading
        sequence-padding characters required, and the original row of the
        first aligned query residue.

    Raises:
        ValueError: If the matrix is not two-dimensional or contains no
            aligned residues.
    """
    if matrix.ndim != 2:
        raise ValueError("Alignment matrix must be two-dimensional.")

    # Transposing makes every path item ``(reference column, query row)``.
    # Sorting in that order lets us emit ANARCI states by IMGT position.
    path = sorted(np.argwhere(matrix.T == 1).tolist())
    if not path:
        raise ValueError("Alignment matrix contains no aligned residues.")

    column_rows = {}
    assigned_rows = set()
    for column, row in path:
        column_rows.setdefault(column, []).append(row)
        assigned_rows.add(row)

    first_column, first_row = path[0]
    last_column, _ = path[-1]
    aligned_columns = sorted(column_rows)
    next_row_by_column = {
        column: column_rows[next_column][0]
        for column, next_column in zip(aligned_columns, aligned_columns[1:])
    }
    imgt_start = first_column
    offset = imgt_start - first_row
    states = []

    for column in range(first_column, last_column + 1):
        imgt_position = column + 1
        if column not in column_rows:
            # No query row occupies this represented reference position.
            states.append(((imgt_position, "d"), None))
            continue

        rows = column_rows[column]
        # The first assigned row matches the reference position. Any further
        # rows assigned to the same column are insertions after that position.
        states.append(((imgt_position, "m"), rows[0] + offset))
        for row in rows[1:]:
            states.append(((imgt_position, "i"), row + offset))

        # Query rows with no matrix assignment, but bracketed by two assigned
        # columns, are also insertions after the earlier IMGT position.
        next_row = next_row_by_column.get(column)
        if next_row is not None:
            for row in range(rows[-1] + 1, next_row):
                if row not in assigned_rows:
                    states.append(((imgt_position, "i"), row + offset))

    return states, imgt_start, first_row


def _apply_scheme(
    states: list[NumberingState], sequence: str, scheme: str, chain_type: str
) -> tuple[list[tuple[tuple[int, str], str]], int, int]:
    """Dispatch to a vendored ANARCI numberer through one call signature."""
    if chain_type in _TCR_CHAIN_TYPES and scheme not in ("imgt", "aho"):
        raise ValueError("TCR chain types support only IMGT or AHo numbering.")

    heavy = chain_type == "H"
    functions = {
        "imgt": number_imgt,
        "aho": lambda current_states, current_sequence: number_aho(
            current_states, current_sequence, chain_type
        ),
        "chothia": (number_chothia_heavy if heavy else number_chothia_light),
        "kabat": (number_kabat_heavy if heavy else number_kabat_light),
        "martin": (number_martin_heavy if heavy else number_martin_light),
        "wolfguy": (number_wolfguy_heavy if heavy else number_wolfguy_light),
    }
    return functions[scheme](states, sequence)


def _number_domain_alignment(
    alignment: np.ndarray,
    sequence: str,
    scheme: str,
    chain_type: str,
) -> list[NumberingRecord]:
    """Return query-row numbering records for one IMGT domain."""
    states, imgt_start, first_row = alignment_to_states(alignment)
    padded_sequence = "-" * imgt_start + sequence[first_row:]
    numbered, start, end = _apply_scheme(
        states, padded_sequence, scheme, chain_type
    )
    numbered = [entry for entry in numbered if entry[1] != "-"]
    if start is None or end is None:
        raise ValueError(
            f"No residues could be numbered for chain type {chain_type}; "
            "the selection may be too short or may not contain an antibody "
            "variable domain."
        )
    if not 0 <= start <= end < len(padded_sequence):
        raise ValueError(
            f"ANARCI returned invalid sequence bounds {start}:{end}."
        )

    padded_rows = [None] * imgt_start + list(range(first_row, len(sequence)))
    query_rows = [
        row for row in padded_rows[start : end + 1] if row is not None
    ]
    if len(query_rows) != len(numbered):
        raise ValueError(
            "ANARCI numbering length does not match its query-row span."
        )

    records = []
    for query_row, ((number, insertion_code), amino_acid) in zip(
        query_rows, numbered
    ):
        if sequence[query_row] != amino_acid:
            raise ValueError(
                f"ANARCI expected {amino_acid} at query row {query_row}, "
                f"but the structure contains {sequence[query_row]}."
            )
        records.append((query_row, number, insertion_code, amino_acid))
    LOGGER.info(
        "Numbered %d residues as %s using %s.",
        len(records),
        chain_type,
        scheme,
    )
    return records


def _split_domains(
    alignment: np.ndarray, chain_type: str
) -> list[_DomainAssignment]:
    """Describe domain views without conflating columns and residue numbers."""
    if alignment.ndim != 2:
        raise ValueError("Alignment matrix must be two-dimensional.")
    is_multidomain = len(chain_type) > 1
    if is_multidomain:
        expected_columns = len(chain_type) * constants.IMGT_MAX_POSITION
        if alignment.shape[1] != expected_columns:
            raise ValueError(
                f"Multi-domain alignment must have {expected_columns} columns."
            )
    domains = []
    for index, domain_type in enumerate(chain_type):
        start = index * constants.IMGT_MAX_POSITION if is_multidomain else 0
        end = (
            start + constants.IMGT_MAX_POSITION
            if is_multidomain
            else alignment.shape[1]
        )
        matrix = alignment[:, start:end]
        rows = np.flatnonzero(np.any(matrix == 1, axis=1))
        domains.append(
            _DomainAssignment(
                chain_type=domain_type,
                reference_span=(start, end),
                query_span=(
                    (int(rows[0]), int(rows[-1]) + 1) if len(rows) else None
                ),
                number_offset=index * constants.DOMAIN_NUMBERING_STRIDE,
                alignment=matrix,
            )
        )
    return domains


def number_alignment(
    alignment: np.ndarray,
    sequence: str,
    scheme: str,
    chain_type: str,
) -> list[NumberingRecord]:
    """Return query-row-to-number records for one alignment.

    Rows index the Q characters of ``sequence``; columns are absolute IMGT
    positions in a [Q, 128 * D] matrix for D domains. Returns a list of
    (query row, number, insertion code, amino acid) tuples. Query rows are
    zero-based; assigned residue numbers include the numbering stride for
    domains after the first.
    """
    chain_types = tuple(chain_type)
    is_multidomain = len(chain_types) > 1

    domains = []
    for domain in _split_domains(alignment, chain_type):
        # Some schemes extend terminal numbering into the supplied sequence.
        # Bound multi-domain inputs so an extension cannot consume a linker
        # or the next domain's first residue. Keep absolute query-row indices.
        query_stop = (
            domain.query_span[1]
            if is_multidomain and domain.query_span is not None
            else len(sequence)
        )
        records = _number_domain_alignment(
            domain.alignment[:query_stop],
            sequence[:query_stop],
            scheme,
            domain.chain_type,
        )
        if domain.number_offset:
            records = [
                (
                    query_row,
                    number + domain.number_offset,
                    insertion_code,
                    amino_acid,
                )
                for query_row, number, insertion_code, amino_acid in records
            ]
        domains.append(records)

    if not is_multidomain:
        return domains[0]

    records = list(domains[0])
    for previous_domain, next_domain in zip(domains, domains[1:]):
        linker_start = previous_domain[-1][0] + 1
        linker_end = next_domain[0][0]
        records.extend(
            (
                query_row,
                previous_domain[-1][1] + linker_index,
                "",
                sequence[query_row],
            )
            for linker_index, query_row in enumerate(
                range(linker_start, linker_end), start=1
            )
        )
        records.extend(next_domain)
    LOGGER.info(
        "Numbered %d residues as multi-domain %s using %s.",
        len(records),
        chain_type,
        scheme,
    )
    return records
