"""Tests for the AbMPNN candidate-generation wrapper.

Parsing tests use real LigandMPNN FASTA headers. Two easy-to-miss properties:
the input record is identified only by having no ``id=`` field, and the score
is ``overall_confidence``, where higher is better.
"""

from pathlib import Path

import pytest

import generate_candidates as gc
from generate_candidates import (
    _parse_description,
    _read_fasta,
    redesigned_positions,
    run_abmpnn,
)

FULL_FV = Path(__file__).parent.parent / "example" / "bococizumab.pdb"

# Real headers from a LigandMPNN run (model_type protein_mpnn, AbMPNN weights).
INPUT_HEADER = (
    "bococizumab, T=0.2, seed=42, num_res=45, num_ligand_res=45, "
    "use_ligand_context=True, ligand_cutoff_distance=8.0, batch_size=2, "
    "number_of_batches=1, model_path=/x/abmpnn.pt"
)
DESIGN_HEADER = (
    "bococizumab, id=2, T=0.2, seed=42, overall_confidence=0.6024, "
    "ligand_confidence=0.6024, seq_rec=0.7111"
)


# --- description parsing ----------------------------------------------------

def test_confidence_and_id_are_parsed_from_a_design_header():
    confidence, design_id = _parse_description(DESIGN_HEADER)
    assert confidence == pytest.approx(0.6024)
    assert design_id == 2


def test_the_input_record_is_identified_by_having_no_id():
    confidence, design_id = _parse_description(INPUT_HEADER)
    assert design_id is None
    assert confidence is None


def test_ligand_confidence_is_not_mistaken_for_the_score():
    """
    Both fields end in 'confidence' and are equal for protein_mpnn, so an
    unanchored pattern would match either and look correct here while picking
    the wrong one on a ligand run.
    """
    header = "x, id=1, overall_confidence=0.1234, ligand_confidence=0.9999"
    confidence, _ = _parse_description(header)
    assert confidence == pytest.approx(0.1234)


def test_a_header_without_a_confidence_does_not_raise():
    confidence, design_id = _parse_description("bococizumab, id=1, T=0.2")
    assert confidence is None
    assert design_id == 1


# --- FASTA reading ----------------------------------------------------------

def test_fasta_records_are_read_in_order(tmp_path):
    path = tmp_path / "x.fa"
    path.write_text(
        f">{INPUT_HEADER}\nQVQL:DIQM\n>{DESIGN_HEADER}\nQVQY:DIQW\n"
    )
    records = _read_fasta(path)
    assert [sequence for _, sequence in records] == ["QVQL:DIQM", "QVQY:DIQW"]
    assert records[1][0] == DESIGN_HEADER


def test_wrapped_sequence_lines_are_joined(tmp_path):
    path = tmp_path / "x.fa"
    path.write_text(f">{DESIGN_HEADER}\nQVQL\nVQSG\n\nAEVK\n")
    assert _read_fasta(path)[0][1] == "QVQLVQSGAEVK"


# --- region resolution ------------------------------------------------------

@pytest.mark.skipif(
    not FULL_FV.exists(), reason=f"needs {FULL_FV.name} in example/"
)
class TestRedesignedPositions:
    def test_default_selects_all_six_cdrs_across_both_chains(self):
        positions = redesigned_positions(FULL_FV)
        assert any(p.startswith("H") for p in positions)
        assert any(p.startswith("L") for p in positions)

    def test_only_positions_present_in_the_structure_are_returned(self):
        """
        IMGT CDR ranges are sparse -- the nominal bounds span 35 positions per
        chain but a real Fv occupies far fewer, so unoccupied numbers must be
        skipped rather than sent to the model to be rejected.
        """
        from pipeline.imgt import IMGT_CDR

        nominal = 2 * sum(high - low + 1 for low, high in IMGT_CDR.values())
        assert 0 < len(redesigned_positions(FULL_FV)) < nominal

    def test_chain_scoping_follows_the_region_name(self):
        heavy = redesigned_positions(FULL_FV, ["CDRH3"])
        light = redesigned_positions(FULL_FV, ["CDRL3"])
        both = redesigned_positions(FULL_FV, ["CDR3"])

        assert all(p.startswith("H") for p in heavy)
        assert all(p.startswith("L") for p in light)
        assert set(both) == set(heavy) | set(light)

    def test_positions_are_imgt_numbers_in_the_cdr_ranges(self):
        from pipeline.imgt import IMGT_CDR

        for position in redesigned_positions(FULL_FV):
            number = int(position[1:])
            assert any(
                low <= number <= high for low, high in IMGT_CDR.values()
            ), position

    def test_an_unrecognised_region_raises(self):
        """Silently redesigning nothing would look like a working run."""
        with pytest.raises(ValueError, match="Unrecognised region"):
            redesigned_positions(FULL_FV, ["CDR4"])

    def test_a_wrong_chain_identifier_raises(self):
        with pytest.raises(ValueError, match="selected no positions"):
            redesigned_positions(FULL_FV, ["CDR3"], heavy_chain="A", light_chain="B")


# --- guards -----------------------------------------------------------------

def test_requesting_no_sequences_returns_nothing_without_resolving_anything(
    monkeypatch,
):
    """
    The cheap check must come first: no weights, no inference code and no
    structure are needed to answer "zero sequences requested".
    """
    def explode(*args, **kwargs):
        raise AssertionError("should not resolve anything")

    monkeypatch.setattr(gc, "_resolve_weights", explode)
    monkeypatch.setattr(gc, "_resolve_code_dir", explode)

    assert run_abmpnn("unused.pdb", "unused", num_seqs=0) == []


def test_missing_weights_name_the_zenodo_record(tmp_path, monkeypatch):
    """The weights are a separate download, so the error has to say where."""
    monkeypatch.delenv(gc.WEIGHTS_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match="zenodo"):
        gc._resolve_weights(tmp_path / "absent.pt")


def test_missing_inference_code_names_the_environment_variable(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(gc.CODE_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match=gc.CODE_ENV_VAR):
        gc._resolve_code_dir(tmp_path)


def test_weights_are_found_through_the_environment_variable(
    tmp_path, monkeypatch
):
    weights = tmp_path / "abmpnn.pt"
    weights.write_bytes(b"not a real checkpoint")
    monkeypatch.setenv(gc.WEIGHTS_ENV_VAR, str(weights))
    assert gc._resolve_weights(None) == weights


def test_the_recorded_checksum_is_a_sha256():
    """Recorded so the download can be verified rather than trusted."""
    assert len(gc.ABMPNN_SHA256) == 64
    assert set(gc.ABMPNN_SHA256) <= set("0123456789abcdef")
    assert gc.ABMPNN_DOI.startswith("10.5281/zenodo.")


def test_the_chain_separator_is_colon_not_slash():
    """
    LigandMPNN joins chains with ':' where AntiFold used '/'. The wrapper pins
    it on the command line, so this constant and that flag must agree.
    """
    assert gc.CHAIN_SEPARATOR == ":"


# --- integration ------------------------------------------------------------
#
# These run AbMPNN for real. They need both halves present -- the weights and a
# ProteinMPNN-compatible checkout -- so they skip rather than fail where either
# is absent, which is the normal state on a machine that has not downloaded a
# 20 MB checkpoint.

def _requirements():
    import os

    try:
        gc._resolve_weights(None)
        gc._resolve_code_dir(os.environ.get(gc.CODE_ENV_VAR))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def designs():
    if not FULL_FV.exists():
        pytest.skip(f"needs {FULL_FV.name} in example/")
    _requirements()

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        yield gc.run_abmpnn(FULL_FV, directory, num_seqs=3, seed=42)


def test_designs_are_returned_with_scores_and_counts(designs):
    assert len(designs) == 3
    for design in designs:
        assert 0.0 <= design["score"] <= 1.0, "confidence should be a probability"
        assert int(design["mutations"]) > 0


def test_designs_keep_the_parent_length(designs):
    """
    Inverse folding is fixed-backbone, so no design can carry an indel. The
    whole mutation count and the grafting discussion depend on this.
    """
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb

    structure = pdb.get_structure(pdb.PDBFile.read(str(FULL_FV)), model=1)
    starts = struc.get_residue_starts(structure)
    lengths = {
        chain: sum(1 for s in starts if structure.chain_id[s] == chain)
        for chain in ("H", "L")
    }

    for design in designs:
        assert len(design["heavy_sequence"]) == lengths["H"]
        assert len(design["light_sequence"]) == lengths["L"]


def test_nothing_outside_the_redesign_set_is_changed(designs):
    """
    The point of the stage: redesign the CDRs and leave the framework alone.
    If the position list were mis-resolved -- wrong numbering, wrong chain
    scoping -- AbMPNN would happily rewrite framework residues and nothing
    else in the pipeline would notice.
    """
    from biotite.sequence import ProteinSequence
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb

    structure = pdb.get_structure(pdb.PDBFile.read(str(FULL_FV)), model=1)
    starts = struc.get_residue_starts(structure)
    redesign = set(redesigned_positions(FULL_FV))

    for design in designs:
        for chain, key in (("H", "heavy_sequence"), ("L", "light_sequence")):
            selected = [s for s in starts if structure.chain_id[s] == chain]
            parent = "".join(
                ProteinSequence.convert_letter_3to1(structure.res_name[s])
                for s in selected
            )
            identifiers = [f"{chain}{structure.res_id[s]}" for s in selected]

            outside = [
                f"{identifier}:{original}->{designed}"
                for identifier, original, designed in zip(
                    identifiers, parent, design[key]
                )
                if original != designed and identifier not in redesign
            ]
            assert not outside, f"framework changed at {outside}"


def test_the_same_seed_reproduces_the_same_designs(designs):
    if not FULL_FV.exists():
        pytest.skip(f"needs {FULL_FV.name} in example/")
    _requirements()

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        repeat = gc.run_abmpnn(FULL_FV, directory, num_seqs=3, seed=42)

    assert [d["heavy_sequence"] for d in repeat] == [
        d["heavy_sequence"] for d in designs
    ]


def test_a_different_seed_gives_different_designs(designs):
    """Guards against the seed being accepted but ignored, as AntiFold's was."""
    if not FULL_FV.exists():
        pytest.skip(f"needs {FULL_FV.name} in example/")
    _requirements()

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        other = gc.run_abmpnn(FULL_FV, directory, num_seqs=3, seed=7)

    assert [d["heavy_sequence"] for d in other] != [
        d["heavy_sequence"] for d in designs
    ]
