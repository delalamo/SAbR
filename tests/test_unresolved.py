"""Metadata-backed loops keep numbering from their complete sequence."""

import io
import warnings

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from sabr.unresolved import (
    insert_ghost_embeddings,
    missing_between,
    missing_residues_from_mmcif,
)


def test_pdb_metadata_chain_model_and_insertion_codes():
    from pathlib import Path

    path = Path(__file__).parent / "data" / "test_heavy_chain.pdb"
    structure = PDBParser(QUIET=True).get_structure("test", path)
    record = {
        "chain": "F",
        "model": None,
        "ssseq": 27,
        "insertion": "A",
        "res_name": "GLY",
    }
    structure.header["missing_residues"] = [
        record,
        {**record, "chain": "X", "ssseq": 28},
        {**record, "model": 999, "ssseq": 29},
    ]
    assert missing_between(structure, "F", ((27, ""), (27, "B"), (30, ""))) == {
        0: "G"
    }
    assert missing_between(structure, "F", ((1, ""), (10, ""))) == {}


def test_cif_metadata_is_retained(tmp_path):
    from pathlib import Path

    path = Path(__file__).parent / "data" / "test_heavy_chain.pdb"
    structure = PDBParser(QUIET=True).get_structure("test", path)
    writer = MMCIFIO()
    writer.set_structure(structure)
    buffer = io.StringIO()
    writer.save(buffer)
    category = "_pdbx_unobs_or_zero_occ_residues."
    names = [
        "auth_asym_id",
        "auth_seq_id",
        "auth_comp_id",
        "PDB_ins_code",
        "PDB_model_num",
        "polymer_flag",
        "occupancy_flag",
    ]
    text = (
        buffer.getvalue()
        + "loop_\n"
        + "\n".join(category + name for name in names)
        + "\nF 27 GLY A 1 Y 1\nF 28 ALA ? 1 Y 0\nF 29 ALA ? 1 N 1\n#\n"
    )
    parsed = MMCIFParser(QUIET=True).get_structure("test", io.StringIO(text))
    metadata = MMCIF2Dict(io.StringIO(text))
    assert "missing_residues" not in parsed.header
    assert missing_residues_from_mmcif(metadata) == [
        {
            "chain": "F",
            "ssseq": 27,
            "res_name": "GLY",
            "insertion": "A",
            "model": 1,
        }
    ]
    assert missing_between(parsed, "F", ((27, ""), (30, "")), metadata) == {
        0: "G"
    }


@pytest.mark.parametrize(
    "positions", [(28, 29), (58, 59), (81, 82), (108, 109)]
)
@pytest.mark.parametrize("format", ["pdb", "cif", "cif-api"])
def test_public_api_with_unresolved_metadata(
    positions, format, tmp_path, monkeypatch
):
    from antibody_cases import load_case, load_cases
    from Bio.PDB import PDBIO

    from sabr import renumber_structure
    from sabr.cli import _read_structure

    case = next(c for c in load_cases() if c["id"] == "1mel_A")
    structure, labels = load_case(case)
    chain = structure[0][case["chain"]]
    residues = list(chain)
    removed = [e["row"] for e in labels if e["imgt_position"] in positions]
    assert removed
    remarks = []
    for row in removed:
        residue = residues[row]
        remarks.append(
            f"REMARK 465     {residue.resname:3s} {chain.id} "
            f"{residue.id[1]:5d}{residue.id[2]}\n"
        )
        chain.detach_child(residue.id)
    writer = PDBIO()
    writer.set_structure(structure)
    buffer = io.StringIO()
    writer.save(buffer)
    path = tmp_path / "missing.pdb"
    path.write_text("".join(remarks) + buffer.getvalue())
    parsed = _read_structure(path)
    assert len(parsed.header["missing_residues"]) == len(removed)
    if format.startswith("cif"):
        writer = MMCIFIO()
        writer.set_structure(parsed)
        buffer = io.StringIO()
        writer.save(buffer)
        names = ("auth_asym_id", "auth_seq_id", "auth_comp_id", "PDB_ins_code")
        category = "_pdbx_unobs_or_zero_occ_residues."
        text = (
            buffer.getvalue()
            + "loop_\n"
            + "\n".join(category + name for name in names)
            + "\n"
        )
        for record in parsed.header["missing_residues"]:
            text += (
                f"{record['chain']} {record['ssseq']} {record['res_name']} "
                f"{record['insertion'] or '?'}\n"
            )
        path = tmp_path / "missing.cif"
        path.write_text(text + "#\n")
        parsed = _read_structure(path)
    options = {}
    if format == "cif-api":
        parsed = MMCIFParser(QUIET=True).get_structure("test", path)
        options["mmcif_dict"] = MMCIF2Dict(path)
        assert "missing_residues" not in parsed.header
    import sabr.api as api

    real_encode, real_select = api.encode, api.select_alignment
    observed_count = len(residues) - len(removed)
    calls = []

    def check_encode(coords, mode):
        assert len(coords) == observed_count
        calls.append("encode")
        return real_encode(coords, mode)

    def check_select(embeddings, gaps, *args, **kwargs):
        assert calls == ["encode"]
        assert len(embeddings) == len(residues)
        assert np.count_nonzero(~np.any(embeddings, axis=1)) == len(removed)
        assert gaps == frozenset()
        calls.append("select_alignment")
        return real_select(embeddings, gaps, *args, **kwargs)

    monkeypatch.setattr(api, "encode", check_encode)
    monkeypatch.setattr(api, "select_alignment", check_select)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = renumber_structure(parsed, case["chain"], **options)
    assert calls == ["encode", "select_alignment"]
    assert [str(item.message) for item in caught] == []
    assert [(r.id[1], r.id[2].strip()) for r in output[0][case["chain"]]] == [
        (e["imgt_position"], e["insertion_code"])
        for e in labels
        if e["row"] not in removed
    ]
    assert len(list(output.get_atoms())) == len(list(parsed.get_atoms()))
    assert not output.header.get("missing_residues")
    if format == "cif-api":
        assert "missing_residues" not in parsed.header
        assert len(missing_residues_from_mmcif(options["mmcif_dict"])) == len(
            removed
        )
    else:
        assert len(parsed.header["missing_residues"]) == len(removed)


def test_ambiguous_metadata_does_not_expand_a_gap():
    from pathlib import Path

    structure = PDBParser(QUIET=True).get_structure(
        "test", Path(__file__).parent / "data" / "test_heavy_chain.pdb"
    )
    record = {"chain": "F", "model": None, "ssseq": 27, "res_name": "GLY"}
    for records in [
        [record, {**record, "res_name": "ALA"}],
        [{**record, "ssseq": "?"}],
        [{**record, "ssseq": 26}],
    ]:
        structure.header["missing_residues"] = records
        assert missing_between(structure, "F", ((26, ""), (28, ""))) == {}
    structure.header["missing_residues"] = [record, record]
    assert missing_between(structure, "F", ((26, ""), (28, ""))) == {0: "G"}
    assert missing_between(structure, "F", ((28, ""), (26, ""))) == {}
    # Explicit mmCIF data takes precedence, even with no missing category.
    assert missing_between(structure, "F", ((26, ""), (28, "")), {}) == {}


def test_ghost_vectors_and_unexplained_gap_indices():
    embeddings = np.arange(5 * 64, dtype=np.float32).reshape(5, 64)
    original = embeddings.copy()
    expanded, sequence, gaps, rows = insert_ghost_embeddings(
        embeddings, "ACDEF", frozenset({0, 2, 3}), {0: "GH", 3: "I"}
    )
    assert sequence == "AGHCDEIF"
    assert rows == (0, None, None, 1, 2, 3, None, 4)
    assert gaps == frozenset({4})
    assert expanded.dtype == embeddings.dtype
    np.testing.assert_array_equal(expanded[[1, 2, 6]], 0)
    np.testing.assert_array_equal(expanded[[0, 3, 4, 5, 7]], original)
    np.testing.assert_array_equal(embeddings, original)
    unchanged, sequence, gaps, rows = insert_ghost_embeddings(
        embeddings, "ACDEF", frozenset({2}), {}
    )
    assert unchanged is embeddings
    assert sequence == "ACDEF"
    assert gaps == frozenset({2})
    assert rows == tuple(range(5))


@pytest.mark.parametrize("metadata_source", ["header", "mmcif"])
def test_force_detected_gaps_matches_no_annotations(
    monkeypatch, metadata_source
):
    import copy
    import warnings

    from antibody_cases import load_case, load_cases

    import sabr.api as api
    from sabr.structure import extract_chain

    case = next(c for c in load_cases() if c["id"] == "1mel_A")
    structure, labels = load_case(case)
    target = structure[0][case["chain"]]
    removed = next(e["row"] for e in labels if e["imgt_position"] == 81)
    residue = list(target)[removed]
    record = {
        "chain": target.id,
        "ssseq": residue.id[1],
        "insertion": residue.id[2].strip(),
        "res_name": residue.resname,
        "model": None,
    }
    target.detach_child(residue.id)
    unannotated = copy.deepcopy(structure)
    unannotated.header["missing_residues"] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = api.renumber_structure(unannotated, target.id)
    options = {}
    if metadata_source == "header":
        structure.header["missing_residues"] = [record]
    else:
        prefix = "_pdbx_unobs_or_zero_occ_residues."
        options["mmcif_dict"] = {
            prefix + "auth_asym_id": [target.id],
            prefix + "auth_seq_id": [str(residue.id[1])],
            prefix + "auth_comp_id": [residue.resname],
            prefix + "PDB_ins_code": [record["insertion"] or "?"],
        }
    data = extract_chain(structure, target.id, None)
    real_select = api.select_alignment
    calls = []

    def check_select(embeddings, gaps, *args, **kwargs):
        assert len(embeddings) == len(data.sequence)
        assert gaps == data.gap_indices
        calls.append(True)
        return real_select(embeddings, gaps, *args, **kwargs)

    def unexpected_metadata(*args, **kwargs):
        pytest.fail("Forced geometry mode must not inspect annotations")

    monkeypatch.setattr(api, "select_alignment", check_select)
    monkeypatch.setattr(api, "missing_between", unexpected_metadata)
    with pytest.warns(UserWarning, match="Skipping DE loop"):
        actual = api.renumber_structure(
            structure, target.id, auto_detect_gaps=True, **options
        )
    assert calls == [True]
    assert [r.id for r in actual[0][target.id]] == [
        r.id for r in expected[0][target.id]
    ]
    np.testing.assert_array_equal(
        [a.coord for a in actual.get_atoms()],
        [a.coord for a in structure.get_atoms()],
    )


def test_auto_detect_gaps_requires_boolean():
    from sabr import renumber_structure

    with pytest.raises(ValueError, match="auto_detect_gaps must be a boolean"):
        renumber_structure(None, "H", auto_detect_gaps="yes")


@pytest.mark.parametrize(
    "case_id,domain,positions",
    [
        ("12e8_H", 0, (11, 12)),
        ("12e8_H", 0, (119, 120, 121)),
        ("1mel_A", 0, (104,)),
        ("6nou_A", 1, (70, 71, 72)),
    ],
)
def test_ghost_framework_gaps_match_independent_labels(
    case_id, domain, positions
):
    from antibody_cases import load_case, load_cases

    from sabr import renumber_structure

    case = next(c for c in load_cases() if c["id"] == case_id)
    structure, labels = load_case(case)
    target = structure[0][case["chain"]]
    residues = list(target)
    removed = {
        e["row"]
        for e in labels
        if e["domain"] == domain and e["imgt_position"] in positions
    }
    assert len(removed) == len(positions)
    records = []
    for row in sorted(removed):
        residue = residues[row]
        records.append(
            {
                "chain": target.id,
                "ssseq": residue.id[1],
                "insertion": residue.id[2].strip(),
                "res_name": residue.resname,
                "model": None,
            }
        )
        target.detach_child(residue.id)
    structure.header["missing_residues"] = records
    result = renumber_structure(structure, target.id, **case["options"])
    remaining_rows = [row for row in range(len(residues)) if row not in removed]
    actual = dict(zip(remaining_rows, list(result[0][target.id]), strict=True))
    for label in labels:
        if label["row"] in removed:
            continue
        residue = actual[label["row"]]
        assert (residue.id[1], residue.id[2].strip()) == (
            label["domain"] * 1000 + label["imgt_position"],
            label["insertion_code"],
        )
    np.testing.assert_array_equal(
        [a.coord for a in result.get_atoms()],
        [a.coord for a in structure.get_atoms()],
    )


def test_ghost_expansion_enforces_max_selected_residues():
    from sabr import constants

    embeddings = np.zeros((1000, constants.EMBED_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="safety limit"):
        insert_ghost_embeddings(
            embeddings,
            "A" * 1000,
            frozenset(),
            {50: "G" * (constants.MAX_SELECTED_RESIDUES - 999)},
        )


def test_boundary_ghost_preserves_flanking_domain_numbering():
    from antibody_cases import load_case, load_cases

    from sabr import renumber_structure

    case = next(c for c in load_cases() if c["id"] == "12e8_H")
    structure, labels = load_case(case)
    target = structure[0][case["chain"]]
    residues = list(target)
    row128 = labels[-1]["row"]
    assert labels[-1]["imgt_position"] == 128
    assert len(residues) > row128 + 1
    residue = residues[row128]
    structure.header["missing_residues"] = [
        {
            "chain": target.id,
            "ssseq": residue.id[1],
            "insertion": residue.id[2].strip(),
            "res_name": residue.resname,
            "model": None,
        }
    ]
    target.detach_child(residue.id)
    result = renumber_structure(structure, target.id)
    out_residues = list(result[0][target.id])
    assert out_residues[row128 - 1].id[1] == 127
    assert out_residues[row128].id[1] == 129


@pytest.mark.parametrize("positions", [(28, 29), (104,)])
def test_ghost_alignment_in_softalign_mode(positions):
    from antibody_cases import load_case, load_cases

    from sabr import renumber_structure

    case = next(c for c in load_cases() if c["id"] == "1mel_A")
    structure, labels = load_case(case)
    target = structure[0][case["chain"]]
    residues = list(target)
    removed = {e["row"] for e in labels if e["imgt_position"] in positions}
    structure.header["missing_residues"] = [
        {
            "chain": target.id,
            "ssseq": residues[row].id[1],
            "insertion": residues[row].id[2].strip(),
            "res_name": residues[row].resname,
            "model": None,
        }
        for row in sorted(removed)
    ]
    for row in removed:
        target.detach_child(residues[row].id)
    result = renumber_structure(structure, target.id, mode="softalign")
    remaining = [row for row in range(len(residues)) if row not in removed]
    actual = dict(zip(remaining, list(result[0][target.id]), strict=True))
    for label in labels:
        if label["row"] in removed:
            continue
        res = actual[label["row"]]
        assert (res.id[1], res.id[2].strip()) == (
            label["imgt_position"],
            label["insertion_code"],
        )


def test_only_gap_skips_without_metadata_are_reported():
    from antibody_cases import load_case, load_cases

    from sabr import renumber_structure

    case = next(c for c in load_cases() if c["id"] == "1mel_A")
    structure, labels = load_case(case)
    chain = structure[0][case["chain"]]
    residues = list(chain)
    declared = [e["row"] for e in labels if e["imgt_position"] in (28, 29)]
    undeclared = next(e["row"] for e in labels if e["imgt_position"] == 81)
    structure.header["missing_residues"] = [
        {
            "chain": chain.id,
            "model": None,
            "ssseq": residues[row].id[1],
            "insertion": residues[row].id[2].strip() or None,
            "res_name": residues[row].resname,
        }
        for row in declared
    ]
    for row in (*declared, undeclared):
        chain.detach_child(residues[row].id)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = renumber_structure(structure, case["chain"])
    # Ghost rows restore the two CDR1 positions before alignment, so IMGT 79
    # and 85 keep their original indices relative to the undeclared DE gap.
    assert [str(item.message) for item in caught] == [
        "Skipping DE loop (79-85) deterministic correction: structural gap "
        f"detected between rows {undeclared - 2} and {undeclared + 3}; using "
        "the raw embedding alignment for this region."
    ]
    assert [(r.id[1], r.id[2].strip()) for r in output[0][case["chain"]]] == [
        (e["imgt_position"], e["insertion_code"])
        for e in labels
        if e["row"] not in (*declared, undeclared)
    ]


def test_mmcif_missing_residues_rejects_mismatched_column_lengths():
    prefix = "_pdbx_unobs_or_zero_occ_residues."
    base = {
        prefix + "auth_asym_id": ["F", "F"],
        prefix + "auth_seq_id": ["27", "28"],
        prefix + "auth_comp_id": ["GLY", "ALA"],
    }
    for bad in (
        {**base, prefix + "auth_seq_id": ["27"]},
        {**base, prefix + "PDB_ins_code": ["?"]},
    ):
        with pytest.raises(ValueError, match="Mismatched column lengths"):
            missing_residues_from_mmcif(bad)


def test_missing_between_supports_imgt_reverse_and_two_char_insertions():
    from antibody_cases import load_case, load_cases

    from sabr import renumber_structure
    from sabr.structure import extract_chain

    case = next(c for c in load_cases() if c["id"] == "1mel_A")
    structure, _ = load_case(case)
    imgt = renumber_structure(structure, case["chain"], scheme="imgt")
    chain = imgt[0][case["chain"]]
    res_list = list(chain)
    res_112a = next(
        r for r in res_list if r.id[1] == 112 and r.id[2].strip() == "A"
    )
    imgt.header = {
        "missing_residues": [
            {
                "chain": chain.id,
                "model": None,
                "ssseq": 112,
                "insertion": "A",
                "res_name": res_112a.resname,
            }
        ]
    }
    chain.detach_child(res_112a.id)
    data = extract_chain(imgt, chain.id, None)
    row_112b = data.residue_ids.index((112, "B"))
    assert missing_between(imgt, chain.id, data.residue_ids) == {row_112b: "G"}

    # Cross-center IMGT gap: 111F and 112G missing between 111E and 112F.
    imgt.header = {
        "missing_residues": [
            {
                "chain": chain.id,
                "model": None,
                "ssseq": 111,
                "insertion": "F",
                "res_name": "CYS",
            },
            {
                "chain": chain.id,
                "model": None,
                "ssseq": 112,
                "insertion": "G",
                "res_name": "GLY",
            },
        ]
    }
    ids = ((111, "E"), (112, "F"), (112, "E"), (112, ""))
    assert missing_between(imgt, chain.id, ids) == {0: "CG"}

    # Multi-character ascending insertion code: 100AA after 100Z.
    imgt.header = {
        "missing_residues": [
            {
                "chain": chain.id,
                "model": None,
                "ssseq": 100,
                "insertion": "AA",
                "res_name": "SER",
            }
        ]
    }
    assert missing_between(imgt, chain.id, ((100, "Z"), (101, ""))) == {0: "S"}
