"""Biopython structure handling."""

import copy
import functools
import json
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import DisorderedResidue
from Bio.PDB.Structure import Structure

from sabr import constants
from sabr.types import FloatArray, NumberingRecord


@dataclass(frozen=True, slots=True)
class _ChainData:
    """Selected residues; coords is [N, 4, 3] in Angstroms (N, CA, C, CB).

    Sequence, IDs, and original-chain indices all have length N. A gap index
    marks the selected row immediately before a detected peptide break.
    """

    coords: FloatArray
    sequence: str
    residue_ids: tuple[tuple[int, str], ...]
    residue_indices: tuple[int, ...]
    gap_indices: frozenset[int]


def _compute_cb(
    n_coord: FloatArray, ca_coord: FloatArray, c_coord: FloatArray
) -> FloatArray:
    """Construct a synthetic CB from N/CA/C [..., 3] Angstrom coordinates.

    Input shapes match and the output retains that shape. Geometry follows
    the fixed bond lengths and angles used to prepare the trained references.
    """
    epsilon = 1e-8

    def normalize(vector):
        length = np.sqrt(
            np.square(vector).sum(axis=-1, keepdims=True) + epsilon
        )
        return vector / length

    direction = normalize(n_coord - ca_coord)
    normal = normalize(np.cross(n_coord - c_coord, direction))
    return ca_coord + (
        constants.CB_BOND_LENGTH * np.cos(constants.CB_BOND_ANGLE) * direction
        + constants.CB_BOND_LENGTH
        * np.sin(constants.CB_BOND_ANGLE)
        * np.cos(constants.CB_DIHEDRAL)
        * np.cross(normal, direction)
        + constants.CB_BOND_LENGTH
        * np.sin(constants.CB_BOND_ANGLE)
        * np.sin(constants.CB_DIHEDRAL)
        * (-normal)
    )


def _validate_structure(structure, chain: str):
    if not isinstance(structure, Structure):
        raise TypeError(
            "structure must be a Bio.PDB.Structure.Structure object."
        )
    if not isinstance(chain, str) or not chain:
        raise ValueError("chain must be a non-empty string.")
    if len(structure) != 1:
        raise ValueError(
            "SAbR requires a structure containing exactly one model."
        )


def _find_chain(structure, chain: str):
    _validate_structure(structure, chain)
    model = next(iter(structure))
    for candidate in model:
        if candidate.id == chain:
            return candidate
    names = [candidate.id for candidate in model]
    raise ValueError(f"Chain '{chain}' not found. Available chains: {names}.")


@functools.cache
def _modified_residue_mapping() -> dict:
    path = files("sabr.assets") / "modified_residues.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["mapping"]


def _parent_residue_name(residue_name: str) -> str | None:
    if residue_name in constants.AA_3TO1:
        return residue_name
    return _modified_residue_mapping().get(residue_name)


def _altloc(value) -> str:
    return str(value or "").strip(" \x00")


def _select_backbone(atoms: list, label: str) -> tuple:
    """Select one internally consistent N/CA/C conformer."""
    names = ("N", "CA", "C")

    def select_atom(name, altloc):
        exact = [
            atom for atom in atoms if atom[0] == name and atom[1] == altloc
        ]
        shared = [atom for atom in atoms if atom[0] == name and atom[1] == ""]
        choices = exact or shared
        if not choices:
            return None
        return max(choices, key=lambda atom: atom[2])

    blank = [select_atom(name, "") for name in names]
    if all(blank):
        return tuple(atom[3] for atom in blank)

    candidates = []
    for altloc in sorted({atom[1] for atom in atoms if atom[1]}):
        selected = [select_atom(name, altloc) for name in names]
        if all(selected):
            candidates.append(
                (sum(atom[2] for atom in selected), altloc, selected)
            )
    if not candidates:
        present = {atom[0] for atom in atoms}
        missing = [name for name in names if name not in present]
        if missing:
            raise ValueError(
                f"Residue {label} is missing required backbone atom(s): "
                f"{', '.join(missing)}."
            )
        raise ValueError(
            f"Residue {label} has no complete backbone conformer because "
            "its N, CA, and C atoms use incompatible altlocs."
        )
    _, _, selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[0]
    return tuple(atom[3] for atom in selected)


def _residue_data(residue) -> tuple:
    label = f"{residue.resname} {residue.id[1]}{residue.id[2].strip()}"
    atoms = [
        (
            atom.name,
            _altloc(atom.altloc),
            float(atom.occupancy or 0.0),
            np.asarray(atom.coord, dtype=np.float64),
        )
        for atom in residue.get_unpacked_list()
        if atom.name in ("N", "CA", "C")
    ]
    return _select_backbone(atoms, label)


def _detect_gaps(coords: FloatArray) -> frozenset[int]:
    """Find breaks from N - 1 C-to-next-N distances in [N, 4, 3] coordinates."""
    if len(coords) < 2:
        return frozenset()
    distances = np.linalg.norm(coords[:-1, 2] - coords[1:, 0], axis=1)
    return frozenset(
        int(index)
        for index in np.where(distances > constants.PEPTIDE_BOND_MAX_DISTANCE)[
            0
        ]
    )


def _backbone_ends(residue) -> list:
    """Return N and C atoms of a residue for peptide-link checks."""
    return [
        atom for atom in residue.get_unpacked_list() if atom.name in ("N", "C")
    ]


def _ends_linked(first_ends: list, second_ends: list) -> bool:
    """Return true when two residues share a compatible C--N peptide bond."""
    for atom in first_ends:
        for partner in second_ends:
            if atom.name == partner.name:
                continue
            labels = _altloc(atom.altloc), _altloc(partner.altloc)
            if all(labels) and labels[0] != labels[1]:
                continue
            coords = np.asarray((atom.coord, partner.coord), dtype=float)
            if np.isfinite(coords).all() and (
                np.linalg.norm(coords[0] - coords[1])
                <= constants.PEPTIDE_BOND_MAX_DISTANCE
            ):
                return True
    return False


def _linked_hetero_indices(chain) -> set[int]:
    """Find HETATM indices peptide-connected to polymer chemistry.

    When a chain contains ATOM residues, HETATM residues must be reachable
    from an ATOM residue through peptide bonds (preventing disconnected
    HETATM dipeptide/oligopeptide ligands from entering the polymer). Chains
    composed solely of HETATM residues keep pairwise amino-acid linkage.
    """
    residues = list(chain)
    hetero_ends = {
        index: ends
        for index, residue in enumerate(residues)
        if residue.id[0].strip() and (ends := _backbone_ends(residue))
    }
    if not hetero_ends:
        return set()
    atom_ends = {
        index: ends
        for index, residue in enumerate(residues)
        if not residue.id[0].strip() and (ends := _backbone_ends(residue))
    }
    if not atom_ends:
        recognized = {
            index
            for index in hetero_ends
            if _parent_residue_name(residues[index].resname) is not None
        }
        return {
            index
            for index, ends in hetero_ends.items()
            if any(
                partner != index and _ends_linked(ends, hetero_ends[partner])
                for partner in recognized
            )
        }
    linked = set()
    frontier = []
    for index, ends in hetero_ends.items():
        if any(_ends_linked(ends, other) for other in atom_ends.values()):
            linked.add(index)
            if _parent_residue_name(residues[index].resname) is not None:
                frontier.append(index)
    while frontier:
        current = frontier.pop()
        current_ends = hetero_ends[current]
        for index, ends in hetero_ends.items():
            if index not in linked and _ends_linked(current_ends, ends):
                linked.add(index)
                if _parent_residue_name(residues[index].resname) is not None:
                    frontier.append(index)
    return linked


def extract_chain(
    structure, chain: str, residue_range: tuple[int, int] | None
) -> _ChainData:
    """Normalize selected polymer residues without modifying the structure.

    Besides producing model coordinates and a one-letter sequence, extraction
    retains each residue's index in the original chain so numbering can later
    be applied to a same-type clone containing all original hetero residues.

    HETATM chemistry alone does not establish polymer membership. A peptide
    link to an ATOM residue or recognized amino acid is required, including
    neighbors outside the requested range. Disconnected ligands are ignored;
    peptide-linked unsupported chemistry still fails explicitly. ATOM
    polymer fragments remain selected across structural gaps.
    """
    target = _find_chain(structure, chain)
    linked_hetero = _linked_hetero_indices(target)
    coords = []
    sequence = []
    residue_ids = []
    residue_indices = []
    normalized = []
    polymer_ids = set()

    # Classify membership before interpreting residue chemistry.
    for index, residue in enumerate(target):
        number = residue.id[1]
        insertion_code = residue.id[2].strip()
        residue_name = residue.resname
        is_atom_record = not residue.id[0].strip()
        if residue_range is not None and not (
            residue_range[0] <= number <= residue_range[1]
        ):
            continue
        if isinstance(residue, DisorderedResidue):
            raise ValueError(
                f"Residue {number}{insertion_code} has ambiguous "
                "microheterogeneous residue names."
            )

        parent_name = _parent_residue_name(residue_name)
        if not is_atom_record and index not in linked_hetero:
            continue
        if parent_name is None and is_atom_record:
            raise ValueError(
                f"Unsupported polymer residue {residue_name} "
                f"{number}{insertion_code}."
            )
        if parent_name is None and is_aa(residue):
            raise ValueError(
                f"Unsupported polymer residue {residue_name} "
                f"{number}{insertion_code}; the pinned CCD snapshot has no "
                "single canonical parent."
            )
        if parent_name is None:
            raise ValueError(
                f"Unsupported peptide-linked residue {residue_name} "
                f"{number}{insertion_code}."
            )

        residue_key = (number, insertion_code)
        if residue_key in polymer_ids:
            raise ValueError(
                f"Residue {number}{insertion_code} has ambiguous "
                "microheterogeneous residue names."
            )
        polymer_ids.add(residue_key)
        backbone = _residue_data(residue)
        normalized.append(
            (
                index,
                number,
                insertion_code,
                parent_name,
                backbone,
            )
        )

    if len(normalized) > constants.MAX_SELECTED_RESIDUES:
        raise ValueError(
            f"Selected chain contains {len(normalized)} polymer residues; "
            f"the safety limit is {constants.MAX_SELECTED_RESIDUES}. Use "
            "residue_range to select one antibody domain."
        )

    # Second pass: build the dense model inputs after residue classification is
    # complete. Modified residues use their canonical parent only for sequence
    # generation; the returned numbering is applied to unchanged source atoms.
    for index, number, insertion_code, parent_name, backbone in normalized:
        if not np.isfinite(backbone).all():
            raise ValueError(
                f"Residue {number}{insertion_code} has non-finite coordinates."
            )
        n_coord, ca_coord, c_coord = backbone
        residue_coords = np.stack(
            (
                n_coord,
                ca_coord,
                c_coord,
                _compute_cb(n_coord, ca_coord, c_coord),
            )
        )
        if not np.isfinite(residue_coords).all():
            raise ValueError(
                f"Residue {number}{insertion_code} has non-finite coordinates."
            )
        coords.append(residue_coords)
        sequence.append(constants.AA_3TO1[parent_name])
        residue_ids.append((number, insertion_code))
        residue_indices.append(index)

    if not coords:
        description = "the requested range" if residue_range else "the chain"
        raise ValueError(
            "No polymer residues with complete backbone found in "
            f"{description}."
        )
    stacked_coords = np.stack(coords)
    return _ChainData(
        stacked_coords,
        "".join(sequence),
        tuple(residue_ids),
        tuple(residue_indices),
        _detect_gaps(stacked_coords),
    )


def _new_residue_ids(
    data: _ChainData,
    numbered: list[NumberingRecord],
    *,
    first_number: int | None = None,
    last_number: int | None = None,
) -> dict[int, tuple[int, str]]:
    if not numbered:
        raise ValueError("ANARCI returned no numbered residues.")
    query_rows = [record[0] for record in numbered]
    if query_rows != sorted(set(query_rows)):
        raise ValueError("ANARCI returned duplicate or unordered query rows.")
    if query_rows[0] < 0 or query_rows[-1] >= len(data.sequence):
        raise ValueError("ANARCI returned a query row outside the structure.")
    if query_rows != list(range(query_rows[0], query_rows[-1] + 1)):
        raise ValueError("ANARCI left an unnumbered internal query row.")

    mapping = {}
    first_row, first_observed_number = numbered[0][:2]
    boundary_start = (
        first_observed_number if first_number is None else first_number
    )
    first_assigned_number = boundary_start - first_row
    for query_index in range(first_row):
        mapping[data.residue_indices[query_index]] = (
            first_assigned_number + query_index,
            "",
        )

    for query_index, number, insertion_code, expected in numbered:
        actual = data.sequence[query_index]
        if expected != actual:
            original = data.residue_ids[query_index]
            raise ValueError(
                f"Residue mismatch at {original[0]}{original[1]}: "
                f"ANARCI expected {expected}, structure contains {actual}."
            )
        mapping[data.residue_indices[query_index]] = (number, insertion_code)

    last_row, last_observed_number = numbered[-1][:2]
    current_number = (
        last_observed_number if last_number is None else last_number
    )
    for query_index in range(last_row + 1, len(data.sequence)):
        current_number += 1
        mapping[data.residue_indices[query_index]] = (current_number, "")
    return mapping


def _check_collisions(
    structure, chain: str, mapping: dict[int, tuple[int, str]]
) -> None:
    target = _find_chain(structure, chain)
    final_ids = []
    for index, residue in enumerate(target):
        if index in mapping:
            number, insertion_code = mapping[index]
            final_id = (residue.id[0], number, insertion_code or " ")
        else:
            final_id = residue.id
        final_ids.append(final_id)
    if len(final_ids) != len(set(final_ids)):
        raise ValueError(
            "Renumbering would collide with an unchanged residue ID outside "
            "the selected range. Renumber the whole chain or choose a "
            "non-overlapping range."
        )


def apply_numbering(
    structure,
    chain: str,
    data: _ChainData,
    numbered: list[NumberingRecord],
    *,
    first_number: int | None = None,
    last_number: int | None = None,
):
    """Return a copy with numbering applied to selected residues."""
    mapping = _new_residue_ids(
        data,
        numbered,
        first_number=first_number,
        last_number=last_number,
    )
    _check_collisions(structure, chain, mapping)

    result = copy.deepcopy(structure)
    # These records use the input author IDs, which are no longer valid for
    # the renumbered chain. Do not let a second call reuse stale gap metadata.
    # Structures assembled in code have no ``header`` attribute.
    header = getattr(result, "header", None)
    if header and "missing_residues" in header:
        header["missing_residues"] = [
            record
            for record in header["missing_residues"]
            if record.get("chain") != chain
        ]
    target = _find_chain(result, chain)
    residues = list(target)
    for residue in residues:
        residue.detach_parent()
    for index, (number, insertion_code) in mapping.items():
        residue = residues[index]
        residue.id = (residue.id[0], number, insertion_code or " ")
    target.child_list = residues
    target.child_dict = {}
    for residue in residues:
        residue.set_parent(target)
        target.child_dict[residue.id] = residue
    return result
