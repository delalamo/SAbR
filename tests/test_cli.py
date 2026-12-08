import json
import logging
import shutil
import warnings
from pathlib import Path

import click
import numpy as np
import pytest
from Bio.PDB import PDBIO, MMCIFParser, PDBParser
from click.testing import CliRunner

import sabr.cli as cli

DATA = Path(__file__).parent / "data"


def _passthrough(captured=None, fail=False):
    def fake(structure, chain, **kwargs):
        logging.getLogger("sabr.test").info("pipeline details")
        if captured is not None:
            captured.update({"chain": chain, **kwargs})
        if fail:
            raise ValueError("planned failure")
        return structure

    return fake


def _with_extended_insertion_code():
    def fake(structure, chain, **kwargs):
        residue = next(structure.get_residues())
        residue.id = (residue.id[0], residue.id[1], "AA")
        return structure

    return fake


def test_cli_maps_the_complete_compact_interface(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    output = tmp_path / "numbered.cif"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
            "-n",
            "kabat",
            "-t",
            "L",
            "--noise-level",
            "0.5",
            "--mode",
            "softalign",
            "--residue-range",
            "2",
            "127",
            "--overwrite",
            "-v",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert captured == {
        "chain": "F",
        "scheme": "kabat",
        "chain_type": "L",
        "noise_level": 0.5,
        "mode": "softalign",
        "residue_range": (2, 127),
        "scfv": False,
        "auto_detect_gaps": False,
    }
    assert "pipeline details" in result.output


def test_cli_reports_library_warnings_in_its_log_format(monkeypatch, tmp_path):
    def fake(structure, chain, **kwargs):
        warnings.warn("planned structural note", UserWarning, stacklevel=2)
        return structure

    monkeypatch.setattr(cli, "renumber_structure", fake)
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "numbered.pdb"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "WARNING: planned structural note" in result.output
    assert "UserWarning" not in result.output
    assert "warnings.warn" not in result.output


def test_cli_defaults_are_deterministic_and_quiet(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    output = tmp_path / "numbered.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["scheme"] == "imgt"
    assert captured["chain_type"] == "auto"
    assert captured["noise_level"] == 0.0
    assert captured["mode"] == "sabr"
    assert captured["residue_range"] is None
    assert captured["scfv"] is False
    assert captured["auto_detect_gaps"] is False
    assert "pipeline details" not in result.output
    assert "Numerical backend:" not in result.output
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("noise_level", ["0.0", "0.2", "0.5", "1.0", "2.0"])
def test_cli_accepts_every_reference_noise_level(
    monkeypatch, tmp_path, noise_level
):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    output = tmp_path / f"noise-{noise_level}.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
            "--noise-level",
            noise_level,
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["noise_level"] == float(noise_level)


@pytest.mark.parametrize("chain_type", ("A", "B", "G", "D"))
def test_cli_accepts_tcr_chain_types(monkeypatch, tmp_path, chain_type):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    output = tmp_path / f"tcr-{chain_type}.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
            "--chain-type",
            chain_type,
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["chain_type"] == chain_type


def test_cli_forwards_scfv_mode(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "scfv.pdb"),
            "--scfv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["chain_type"] == "auto"
    assert captured["scfv"] is True


@pytest.mark.parametrize("chain_type", ("H,K", "HK,HL", "HHK,HHL"))
def test_cli_forwards_comma_separated_domain_candidates(
    monkeypatch, tmp_path, chain_type
):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / f"{chain_type.replace(',', '-')}.pdb"),
            "--chain-type",
            chain_type,
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["chain_type"] == chain_type


def test_cli_overwrite_protection(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())
    output = tmp_path / "exists.pdb"
    output.write_text("existing")
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert output.read_text() == "existing"


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("output_format", ["pdb", "cif", "auto-mmcif"])
def test_cli_destination_created_during_write(
    monkeypatch, tmp_path, overwrite, output_format
):
    requested = tmp_path / (
        "raced.cif" if output_format == "cif" else "raced.pdb"
    )
    output = requested
    renumber = _passthrough()
    if output_format == "auto-mmcif":
        output = requested.with_suffix(".cif")
        renumber = _with_extended_insertion_code()
    monkeypatch.setattr(cli, "renumber_structure", renumber)
    original_write = cli._write_structure
    expected = []

    def write_with_competing_output(structure, path):
        original_write(structure, path)
        expected.append(path.read_bytes())
        # Simulate another process winning the race after the initial check.
        with output.open("x") as competing:
            competing.write("created by another process")

    monkeypatch.setattr(cli, "_write_structure", write_with_competing_output)
    args = [
        "-i",
        str(DATA / "test_heavy_chain.pdb"),
        "-c",
        "F",
        "-o",
        str(requested),
    ]
    if overwrite:
        args.append("--overwrite")
    result = CliRunner().invoke(cli.main, args)
    assert len(expected) == 1
    if overwrite:
        assert result.exit_code == 0, result.output
        assert output.read_bytes() == expected[0]
    else:
        assert result.exit_code != 0
        assert "Output already exists" in result.output
        assert "--overwrite" in result.output
        assert output.read_text() == "created by another process"
    assert list(tmp_path.iterdir()) == [output]


def test_cli_preserves_dangling_output_symlink(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())
    target = tmp_path / "missing.pdb"
    output = tmp_path / "linked.pdb"
    output.symlink_to(target)
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert output.is_symlink()
    assert output.readlink() == target
    assert not target.exists()
    assert list(tmp_path.iterdir()) == [output]


def test_cli_link_failure_leaves_no_output_or_temporary_file(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())

    def fail_link(source, destination):
        assert source.is_file()
        raise OSError("hard links unavailable")

    monkeypatch.setattr(cli.os, "link", fail_link)
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "failed.pdb"),
        ],
    )
    assert result.exit_code != 0
    assert "hard links unavailable" in result.output
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("existing_output", [False, True])
def test_cli_rejects_duplicate_pdb_atoms(
    monkeypatch, tmp_path, existing_output
):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    lines = (DATA / "test_heavy_chain.pdb").read_text().splitlines(True)
    index = next(i for i, line in enumerate(lines) if line.startswith("ATOM"))
    lines.insert(index + 1, lines[index])
    input_path = tmp_path / "duplicate.pdb"
    input_path.write_text("".join(lines))
    output = tmp_path / "numbered.pdb"
    if existing_output:
        output.write_text("existing")

    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(input_path),
            "-c",
            "F",
            "-o",
            str(output),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert "defined twice" in result.output
    assert "line" in result.output
    assert captured == {}
    if existing_output:
        assert output.read_text() == "existing"
        assert set(tmp_path.iterdir()) == {input_path, output}
    else:
        assert not output.exists()
        assert list(tmp_path.iterdir()) == [input_path]


def test_cli_uses_mmcif_for_extended_insertion_codes_by_default(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        cli, "renumber_structure", _with_extended_insertion_code()
    )
    requested = tmp_path / "numbered.pdb"
    output = tmp_path / "numbered.cif"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(requested),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not requested.exists()
    assert output.exists()
    assert "automatically saving mmCIF output" in result.output
    assert "--no-mmcif" in result.output
    parsed = MMCIFParser(QUIET=True).get_structure("output", output)
    assert next(parsed.get_residues()).id[2] == "AA"


def test_no_mmcif_rejects_extended_insertion_codes(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli, "renumber_structure", _with_extended_insertion_code()
    )
    output = tmp_path / "numbered.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
            "--no-mmcif",
        ],
    )
    assert result.exit_code != 0
    assert "printable ASCII insertion" in result.output
    assert list(tmp_path.iterdir()) == []


def test_automatic_mmcif_respects_overwrite_protection(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli, "renumber_structure", _with_extended_insertion_code()
    )
    requested = tmp_path / "numbered.pdb"
    output = tmp_path / "numbered.cif"
    output.write_text("existing")
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(requested),
        ],
    )
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert output.read_text() == "existing"
    assert not requested.exists()


def test_cli_failure_leaves_no_output_or_temporary_file(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(fail=True))
    output = tmp_path / "failed.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code != 0
    assert "planned failure" in result.output
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", ("sabr", "softalign"))
def test_real_cli_round_trip(tmp_path, mode):
    source = PDBParser(QUIET=True).get_structure(
        "input", DATA / "test_heavy_chain.pdb"
    )
    # The fixture is already IMGT numbered. Offset IDs so a no-op cannot pass.
    for residue in source[0]["F"]:
        residue.id = (residue.id[0], residue.id[1] + 500, residue.id[2])
    input_path = tmp_path / "offset.pdb"
    writer = PDBIO()
    writer.set_structure(source)
    writer.save(str(input_path))
    output = tmp_path / "numbered.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(input_path),
            "-c",
            "F",
            "-o",
            str(output),
            "-t",
            "H,K",
            "--mode",
            mode,
        ],
    )
    assert result.exit_code == 0, result.output
    parsed = PDBParser(QUIET=True).get_structure("output", output)
    golden = json.loads((DATA / "numbering_baseline.json").read_text())["H"][
        "schemes"
    ]["imgt"]
    assert [(r.id[1], r.id[2].strip()) for r in parsed[0]["F"]] == [
        (n, code.strip()) for n, code, _ in golden["numbered"]
    ]
    assert [r.resname for r in parsed.get_residues()] == [
        r.resname for r in source.get_residues()
    ]
    before, after = list(source.get_atoms()), list(parsed.get_atoms())
    assert len(before) == len(after)
    for a, b in zip(before, after, strict=True):
        assert (a.name, a.altloc, a.element, a.occupancy, a.bfactor) == (
            b.name,
            b.altloc,
            b.element,
            b.occupancy,
            b.bfactor,
        )
        np.testing.assert_allclose(a.coord, b.coord, rtol=0, atol=0.00051)


def test_cli_processes_structural_gap_automatically(tmp_path):
    output = tmp_path / "8sve-numbered.cif"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "8sve_L.pdb"),
            "-c",
            "M",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_8sve_cli_mmcif_round_trip_matches_full_golden(tmp_path):
    golden = json.loads((DATA / "8sve_cdr1_imgt.json").read_text())
    output = tmp_path / "8sve-numbered.cif"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "8sve_L.pdb"),
            "-c",
            "M",
            "-o",
            str(output),
            "-t",
            "K",
        ],
    )
    assert result.exit_code == 0, result.output
    parsed = MMCIFParser(QUIET=True).get_structure("output", output)
    actual = [
        [residue.id[1], residue.id[2].strip()]
        for residue in parsed[0]["M"]
        if not residue.id[0].strip()
    ]
    assert actual == [[item[2], item[3]] for item in golden["mapping"]]


def test_cli_accepts_mmcif_input(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())
    output = tmp_path / "numbered.cif"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_minimal.cif"),
            "-c",
            "A",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output == (
        "WARNING: Non-atomic mmCIF categories are not preserved when parsed "
        "with Biopython.\n"
    )
    parsed = MMCIFParser(QUIET=True).get_structure("output", output)
    assert parsed[0]["A"]


@pytest.mark.parametrize("invalid_side", ["input", "output"])
def test_cli_rejects_unsupported_file_extensions(
    monkeypatch, tmp_path, invalid_side
):
    monkeypatch.setattr(
        cli,
        "renumber_structure",
        lambda *args, **kwargs: pytest.fail(
            "unsupported extension reached pipeline"
        ),
    )
    input_path = DATA / "test_heavy_chain.pdb"
    output_path = tmp_path / "numbered.pdb"
    if invalid_side == "input":
        input_path = tmp_path / "structure.txt"
        shutil.copyfile(DATA / "test_heavy_chain.pdb", input_path)
    else:
        output_path = tmp_path / "numbered.txt"
    result = CliRunner().invoke(
        cli.main,
        ["-i", str(input_path), "-c", "F", "-o", str(output_path)],
    )
    assert result.exit_code != 0
    assert ".pdb, .cif, or .mmcif" in result.output
    assert not output_path.exists()


@pytest.mark.parametrize(
    "stage,error",
    [("write", OSError), ("write", click.ClickException), ("replace", OSError)],
)
@pytest.mark.parametrize("existing", [False, True])
def test_writer_failure_removes_partial_temporary_file(
    monkeypatch, tmp_path, stage, error, existing
):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())

    def fail_after_partial_write(structure, path):
        if stage == "write":
            path.write_text("partial")
        raise error("planned writer failure")

    if stage == "write":
        monkeypatch.setattr(cli, "_write_structure", fail_after_partial_write)
    else:
        monkeypatch.setattr(cli.os, "replace", fail_after_partial_write)
    output = tmp_path / "failed.pdb"
    if existing:
        output.write_bytes(b"original")
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert "planned writer failure" in result.output
    assert list(tmp_path.iterdir()) == ([output] if existing else [])
    if existing:
        assert output.read_bytes() == b"original"


def test_cleanup_failure_does_not_replace_original_error(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough())

    def fail_after_partial_write(structure, path):
        path.write_text("partial")
        raise OSError("original writer failure")

    original_unlink = Path.unlink

    def fail_temporary_cleanup(path, *args, **kwargs):
        if path.name.startswith(".failed."):
            raise OSError("cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(cli, "_write_structure", fail_after_partial_write)
    monkeypatch.setattr(Path, "unlink", fail_temporary_cleanup)
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "failed.pdb"),
        ],
    )
    assert result.exit_code != 0
    assert "original writer failure" in result.output
    assert "cleanup failure" in result.output


def test_pdb_output_rejects_extended_insertion_codes():
    structure = PDBParser(QUIET=True).get_structure(
        "heavy", DATA / "test_heavy_chain.pdb"
    )
    residue = list(structure[0]["F"])[0]
    residue.detach_parent()
    residue.id = (" ", residue.id[1], "AA")
    with pytest.raises(ValueError, match="printable ASCII insertion"):
        cli._validate_pdb_output(structure)


def test_verbose_mode_reports_backend_and_traceback(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(fail=True))
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "failed.pdb"),
            "--verbose",
        ],
    )
    assert result.exit_code != 0
    assert "Numerical backend: NumPy/SciPy (CPU)" in result.output
    assert "Traceback (most recent call last)" in result.output


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda chain, residue: setattr(chain, "id", "AB"), "chain character"),
        (
            lambda chain, residue: setattr(residue, "id", (" ", 10000, " ")),
            "residue number",
        ),
        (
            lambda chain, residue: setattr(residue, "id", (" ", -1000, " ")),
            "residue number",
        ),
        (
            lambda chain, residue: setattr(residue, "id", (" ", 1, "\x01")),
            "insertion character",
        ),
    ],
)
def test_every_pdb_field_limit_is_validated(mutation, message):
    structure = PDBParser(QUIET=True).get_structure(
        "heavy", DATA / "test_heavy_chain.pdb"
    )
    chain = structure[0]["F"]
    residue = list(chain)[0]
    mutation(chain, residue)
    with pytest.raises(ValueError, match=message):
        cli._validate_pdb_output(structure)


def test_pdb_atom_count_limit_is_validated(monkeypatch):
    structure = PDBParser(QUIET=True).get_structure(
        "heavy", DATA / "test_heavy_chain.pdb"
    )
    atom = next(structure.get_atoms())
    monkeypatch.setattr(
        structure,
        "get_atoms",
        lambda: (atom for _ in range(100_000)),
    )
    with pytest.raises(ValueError, match="99,999 atoms"):
        cli._validate_pdb_output(structure)


def test_help_and_version_are_available():
    runner = CliRunner()
    help_result = runner.invoke(cli.main, ["--help"])
    version_result = runner.invoke(cli.main, ["--version"])
    assert help_result.exit_code == 0
    assert "--noise-level" in help_result.output
    assert "--scfv" in help_result.output
    assert "--mode" in help_result.output
    assert "--no-mmcif" in help_result.output
    assert version_result.exit_code == 0


@pytest.mark.parametrize("flag", ["--auto-detect-gaps", "--auto_detect_gaps"])
def test_cli_forces_geometry_gap_handling(monkeypatch, tmp_path, flag):
    captured = {}
    monkeypatch.setattr(cli, "renumber_structure", _passthrough(captured))
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(tmp_path / "numbered.pdb"),
            flag,
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["auto_detect_gaps"] is True


def test_cli_falls_back_when_hardlinks_are_unsupported(monkeypatch, tmp_path):
    import errno

    monkeypatch.setattr(cli, "renumber_structure", _passthrough())

    def fail_enotsup(source, destination):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(cli.os, "link", fail_enotsup)
    output = tmp_path / "fallback.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert list(tmp_path.iterdir()) == [output]

    # Race during fallback still refuses to clobber an existing file.
    original_write = cli._write_structure

    def write_with_race(structure, path):
        original_write(structure, path)
        raced.write_text("existing")

    monkeypatch.setattr(cli, "_write_structure", write_with_race)
    raced = tmp_path / "raced.pdb"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(DATA / "test_heavy_chain.pdb"),
            "-c",
            "F",
            "-o",
            str(raced),
        ],
    )
    assert result.exit_code != 0
    assert "Output already exists" in result.output
    assert raced.read_text() == "existing"


def test_read_structure_parses_mmcif_once(monkeypatch):
    from Bio.PDB import MMCIF2Dict as mmcif2dict_mod

    calls = 0
    original_init = mmcif2dict_mod.MMCIF2Dict.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(mmcif2dict_mod.MMCIF2Dict, "__init__", counting_init)
    structure = cli._read_structure(DATA / "test_minimal.cif")
    assert calls == 1
    assert "missing_residues" in structure.header
