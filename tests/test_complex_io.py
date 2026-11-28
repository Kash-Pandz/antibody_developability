"""
Tests for starting-complex ingestion.
"""

from pathlib import Path

import numpy as np
import pytest

from pipeline.complex_io import ingest_complex
from pipeline.utils import structure_prep as prep

EXAMPLE = Path(__file__).parent.parent / "example"
CRYSTAL = EXAMPLE / "trastuzumab.pdb"
COFOLDED = EXAMPLE / "bococizumab_AF3.pdb"

pytestmark = pytest.mark.skipif(
    not CRYSTAL.exists() or not COFOLDED.exists(),
    reason="needs the example complexes",
)


# --- chain detection --------------------------------------------------------

def test_opposite_chain_conventions_are_both_detected():
    """The whole point: neither file's convention is assumed."""
    crystal = prep.detect_chains(prep.read_any(CRYSTAL))
    cofolded = prep.detect_chains(prep.read_any(COFOLDED))

    assert (crystal["heavy"], crystal["light"], crystal["antigen"]) == ("B", "A", ["C"])
    assert (cofolded["heavy"], cofolded["light"], cofolded["antigen"]) == ("B", "C", ["A"])


def test_the_antigen_is_whatever_anarci_refuses_to_number():
    roles = prep.detect_chains(prep.read_any(CRYSTAL))["detected"]
    assert roles["C"] == "antigen"
    assert sorted(roles.values()) == ["antigen", "heavy", "light"]


def test_ambiguous_chains_raise_rather_than_guess(tmp_path):
    """
    Two light chains and no heavy cannot be resolved, and a guess would score
    silently. The message has to name what was found so it can be overridden.
    """
    atoms = prep.read_any(CRYSTAL)
    light = atoms[atoms.chain_id == "A"].copy()
    light.chain_id[:] = "D"
    doubled = atoms[atoms.chain_id != "B"] + light

    with pytest.raises(ValueError, match="Expected exactly one heavy"):
        prep.detect_chains(doubled)


# --- numbering --------------------------------------------------------------

def test_constant_domains_are_trimmed_away():
    """A Fab chain carries V+C; ANARCI numbers only V, so the rest must go."""
    atoms = prep.read_any(CRYSTAL)
    heavy = prep.renumber_variable_domain(atoms, "B", "H", "VH")

    assert heavy["residues_in_chain"] == 220
    assert heavy["residues_numbered"] == 120
    assert heavy["trimmed_at_end"] > 0
    assert 1 <= heavy["first_imgt"] and heavy["last_imgt"] <= 128


def test_crucial_are_verified_not_trusted():
    numbering = [(23, "", "C"), (41, "", "W"), (104, "", "C"), (118, "", "W")]
    assert prep.check_crucial(numbering, "ok")["imgt_23"] == "C"


def test_wrong_crucial_raise():
    """A structure numbered wrongly must not reach the scorers."""
    numbering = [(23, "", "A"), (41, "", "W"), (104, "", "C"), (118, "", "W")]
    with pytest.raises(ValueError, match="crucial positions are wrong"):
        prep.check_crucial(numbering, "broken")


# --- CDRs -------------------------------------------------------------------

def test_cdr_lengths_are_occupancy_not_window_width():
    """
    IMGT CDR ranges are fixed-width windows with deliberate gaps, so a CDR's
    length is how many positions it occupies, not the width of its range.
    Treating unoccupied positions as missing density flagged every antibody.
    """
    atoms = prep.read_any(CRYSTAL)
    heavy = prep.renumber_variable_domain(atoms, "B", "H", "VH")
    cdrs = prep.cdr_map(heavy["numbering"], "H")

    assert cdrs["CDR1"]["length"] == 8          # window 27-38 is 12 wide
    assert cdrs["CDR1"]["sequence"] == "GFNIKDTY"
    assert cdrs["CDR3"]["sequence"] == "SRWGGDGFYAMDY"
    assert all(r.startswith("H") for r in cdrs["CDR1"]["residues"])
    assert "absent_positions" not in cdrs["CDR1"]


# --- missing density --------------------------------------------------------

def test_an_intact_structure_has_no_chain_breaks():
    report = ingest_complex(CRYSTAL, Path("/tmp/abdev_ingest_intact"))
    assert report["chain_breaks"] == []


def test_a_deleted_residue_is_found_as_a_break(tmp_path):
    """
    Geometric detection, because neither the numbering nor PDBFixer can be
    relied on: ANARCI numbers whatever sequence it is handed, and
    findMissingResidues needs SEQRES records.
    """
    import biotite.structure.io.pdb as pdb

    report = ingest_complex(COFOLDED, tmp_path / "ref", source="predicted", fix=False)
    atoms = prep.read_any(report["complex_pdb"])

    # Remove a residue from the middle of CDR-H2.
    gapped = atoms[~((atoms.chain_id == "H") & (atoms.res_id == 58))]
    out = tmp_path / "gapped.pdb"
    written = pdb.PDBFile()
    written.set_structure(gapped)
    written.write(str(out))

    breaks = prep.chain_breaks(prep.read_any(out), "H")
    assert breaks, "deleting a residue should open a detectable gap"
    assert any("CDR2" in b["in_cdr"] for b in breaks)


# --- confidence -------------------------------------------------------------

def test_b_factors_survive_the_repair():
    """
    PDBFixer writes through OpenMM, which zeroes the temperature-factor
    column, so a repair would otherwise silently discard pLDDT or B-factors.
    """
    report = ingest_complex(CRYSTAL, Path("/tmp/abdev_ingest_bf"))
    assert report["fix"]["fixed"] is True
    assert report["fix"]["b_factors_restored"] > 0
    assert report["confidence"]["mean_b_factor_fv"] > 0


def test_the_confidence_column_is_labelled_by_provenance(tmp_path):
    """pLDDT and a crystallographic B-factor point in opposite directions."""
    crystal = ingest_complex(CRYSTAL, tmp_path / "x", source="crystal")
    cofolded = ingest_complex(
        COFOLDED, tmp_path / "y", source="predicted", fix=False
    )

    assert crystal["confidence_field"] == "b_factor"
    assert cofolded["confidence_field"] == "plddt"
    assert "mean_plddt_paratope" in cofolded["confidence"]


# --- interface --------------------------------------------------------------

def test_the_paratope_is_mostly_cdr_for_a_real_complex():
    """
    A cofolded model docked onto the wrong face of the Fv would still produce
    an interface; a framework-dominated paratope is that signature.
    """
    report = ingest_complex(CRYSTAL, Path("/tmp/abdev_ingest_iface"))
    interface = report["interface"]

    assert interface["paratope_residues"] > 5
    assert interface["epitope_residues"] > 5
    assert interface["cdr_fraction_of_paratope"] > 0.5


# --- output contract --------------------------------------------------------

@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    return ingest_complex(CRYSTAL, tmp_path_factory.mktemp("ingested"))


def test_output_uses_the_normalised_chain_identifiers(ingested):
    atoms = prep.read_any(ingested["complex_pdb"])
    assert set(np.unique(atoms.chain_id)) == {"H", "L", "A"}


def test_output_is_imgt_numbered(ingested):
    atoms = prep.read_any(ingested["complex_pdb"])
    for chain in ("H", "L"):
        numbers = atoms.res_id[atoms.chain_id == chain]
        assert numbers.min() >= 1 and numbers.max() <= 128


def test_the_fv_file_holds_only_the_variable_domains(ingested):
    atoms = prep.read_any(ingested["fv_pdb"])
    assert set(np.unique(atoms.chain_id)) == {"H", "L"}


def test_the_defaults_in_runconfig_match_what_ingestion_writes(ingested):
    """
    Otherwise the pipeline would still need chain flags for an ingested
    complex, which is the problem ingestion exists to remove.
    """
    from pipeline.utils.data_classes import RunConfig

    config = RunConfig(
        heavy_sequence="A", light_sequence="A", output_directory=Path("/tmp/abdev_cfg")
    )
    atoms = prep.read_any(ingested["complex_pdb"])

    assert config.heavy_chain_in_complex in set(np.unique(atoms.chain_id))
    assert config.light_chain_in_complex in set(np.unique(atoms.chain_id))
    assert config.antigen_chains in set(np.unique(atoms.chain_id))


def test_the_ingested_complex_satisfies_the_grafting_contract(ingested, tmp_path):
    """End-to-end: the normalised complex is consumable with no chain flags."""
    from pipeline.grafting import graft_fv_onto_complex

    output = graft_fv_onto_complex(
        Path(ingested["fv_pdb"]),
        Path(ingested["complex_pdb"]),
        "H",
        "L",
        "A",
        tmp_path / "grafted.pdb",
    )
    assert output.exists()
    atoms = prep.read_any(output)
    assert set(np.unique(atoms.chain_id)) == {"H", "L", "A"}


def test_the_report_records_what_is_needed_to_reproduce_it(ingested):
    for key in ("input", "source", "chains", "fix", "interface", "confidence"):
        assert key in ingested, key
    assert Path(ingested["report_json"]).exists()
