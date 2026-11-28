import shutil
from pathlib import Path

import pandas as pd
import pytest

from pipeline.pipeline_orchestration import pipeline
from pipeline.utils.data_classes import RunConfig

FIXTURE = Path(__file__).parent / "fixtures" / "mini_fv.pdb"

HEAVY = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
         "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS")
LIGHT = ("DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
         "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK")

# Reverts the known CDR2 NG deamidation hotspot; introduces an NVT sequon in CDR1.
REVERTANT = HEAVY.replace("YPTNGYT", "YPTQGYT")
GLYCOSYLATED = HEAVY.replace("GFNIKDTYIH", "GFNVTDTYIH")


@pytest.fixture
def stubbed(monkeypatch):
    """Stand in for ABodyBuilder2 and AbMPNN; everything else runs for real."""

    def fake_predict_fv(heavy, light, output_path, **kwargs):
        # **kwargs absorbs backend=; the fixture is already IMGT-numbered, so
        # no renumbering stand-in is needed.
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FIXTURE, output_path)
        return output_path

    def fake_run_abmpnn(pdb_path, out_dir, **kwargs):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        # score is AbMPNN's overall_confidence, where higher is better.
        return [
            {"heavy_sequence": REVERTANT, "light_sequence": LIGHT,
             "score": 0.60, "mutations": "1"},
            {"heavy_sequence": GLYCOSYLATED, "light_sequence": LIGHT,
             "score": 0.57, "mutations": "3"},
        ]

    monkeypatch.setattr("pipeline.structure_steps.predict_fv", fake_predict_fv)
    monkeypatch.setattr("pipeline.generation_steps.run_abmpnn", fake_run_abmpnn)


@pytest.fixture
def config(tmp_path):
    return RunConfig(
        heavy_sequence=HEAVY,
        light_sequence=LIGHT,
        output_directory=tmp_path / "out",
    )


def test_pipeline_writes_a_row_per_candidate(stubbed, config):
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv")
    assert list(output.name) == ["parent", "candidate_001", "candidate_002"]

    # Discarded candidates are reported but carry no downstream metrics.
    analysed = output[output.discarded_by.isna()]
    assert analysed["TAP-overall_flag"].isin(["green", "amber", "red"]).all()
    assert analysed.sap_total.notna().all()


def test_structures_and_sap_files_are_written(stubbed, config):
    pipeline(config)

    for name in ("parent", "candidate_001"):
        assert (config.output_directory / "antibody_models" / f"{name}_model.pdb").exists()
        assert (config.output_directory / "sap" / f"{name}_sap.csv").exists()


def test_glycosylation_candidate_is_discarded(stubbed, config):
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv")
    discarded = output.set_index("name").discarded_by
    assert discarded["candidate_002"] == "liabilities"
    assert pd.isna(discarded["candidate_001"])


def test_discarded_candidates_are_not_analysed(stubbed, config):
    pipeline(config)

    assert not (config.output_directory / "sap" / "candidate_002_sap.csv").exists()


def test_parent_is_never_discarded(stubbed, config):
    config.dq_sequence_liabilities = ["oxidation", "deamidation", "glycosylation"]
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert pd.isna(output.discarded_by["parent"])


def test_a_failing_candidate_does_not_abort_the_run(stubbed, config, monkeypatch):
    real_tap = __import__("pipeline.structure_steps", fromlist=["run_tap"]).run_tap

    def flaky_tap(candidate, cfg):
        if candidate.name == "candidate_001":
            raise RuntimeError("TAP blew up")
        return real_tap(candidate, cfg)

    monkeypatch.setattr("pipeline.pipeline_orchestration.run_tap", flaky_tap)
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert output.discarded_by["candidate_001"] == "flaky_tap failure"
    assert pd.isna(output.discarded_by["parent"])


def test_sequence_properties_reach_the_output(stubbed, config):
    """pI and charge are computed pre-fold, so every row must carry them."""
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv")
    for column in (
        "fv_pi",
        "vh_pi",
        "vl_pi",
        "fv_charge_ph6",
        "vh_vl_charge_asymmetry",
        "fv_net_positive_at_formulation_ph",
    ):
        assert column in output.columns, column
    assert output.fv_pi.notna().all()

    # And the charge delta against the parent, which is zero on its own row.
    assert "delta_fv_charge_ph6" in output.columns
    parent = output.set_index("name").loc["parent"]
    assert parent["delta_fv_charge_ph6"] == 0.0


def test_a_candidate_discarded_on_sequence_still_has_its_properties(
    stubbed, config
):
    """
    The reason sequence properties are computed before filtering: a candidate
    dropped for a glycosylation sequon has no structure and therefore no TAP,
    SAP, but its charge and pI are still perfectly well defined.
    """
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    discarded = output.loc["candidate_002"]

    assert discarded.discarded_by == "liabilities"
    assert pd.isna(discarded.sap_total)
    assert not pd.isna(discarded.fv_pi)


# --- binding gate ----------------------------------------------------------

def test_binding_step_is_skipped_without_a_complex(stubbed, config, monkeypatch):
    called = []
    monkeypatch.setattr(
        "pipeline.pipeline_orchestration.binding_ddg",
        lambda c, cfg: called.append(c.name) or c,
    )
    pipeline(config)
    assert called == []


def test_binding_gate_discards_before_folding(stubbed, config, monkeypatch, tmp_path):
    """A candidate that loses binding must not be folded or scored."""
    scores = {"parent": 0.0, "candidate_001": 0.5, "candidate_002": 6.0}

    def fake_binding(candidate, cfg):
        candidate.binding_ddg = scores[candidate.name]
        candidate.binding_score = -47.0 + scores[candidate.name]
        return candidate

    monkeypatch.setattr("pipeline.pipeline_orchestration.binding_ddg", fake_binding)
    config.complex_structure = tmp_path / "complex.pdb"
    config.max_binding_loss = 2.0
    config.dq_sequence_liabilities = []  # isolate the binding gate
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert output.discarded_by["candidate_002"] == "binding"
    assert pd.isna(output.discarded_by["candidate_001"])
    assert not (config.output_directory / "sap" / "candidate_002_sap.csv").exists()
    assert (config.output_directory / "sap" / "candidate_001_sap.csv").exists()


def test_binding_columns_reach_the_output(stubbed, config, monkeypatch, tmp_path):
    def fake_binding(candidate, cfg):
        candidate.binding_ddg = 1.0
        candidate.binding_score = -46.0
        candidate.binding_sd = 0.4
        return candidate

    monkeypatch.setattr("pipeline.pipeline_orchestration.binding_ddg", fake_binding)
    config.complex_structure = tmp_path / "complex.pdb"
    config.dq_sequence_liabilities = []
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv")
    for column in ("binding_score", "binding_ddg", "binding_sd"):
        assert column in output.columns
    assert output.binding_ddg.notna().all()


def test_delta_columns_are_written_against_the_parent(stubbed, config):
    config.dq_sequence_liabilities = []
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert "delta_sap_total" in output.columns
    assert "delta_TAP-psh" in output.columns

    # The parent is its own reference, so every delta on its row is zero.
    assert output.delta_sap_total["parent"] == 0.0
    assert output["delta_TAP-psh"]["parent"] == 0.0

    # And a candidate's delta is its value minus the parent's.
    assert output.delta_sap_total["candidate_001"] == pytest.approx(
        output.sap_total["candidate_001"] - output.sap_total["parent"]
    )


def test_inherited_liability_does_not_discard_every_candidate(stubbed, config):
    # The parent carries the CDR2 NG deamidation motif. Filtering on liabilities
    # absolutely would discard the revertant that removes it, which is the whole
    # point of the campaign.
    config.dq_sequence_liabilities = ["deamidation"]
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert pd.isna(output.discarded_by["candidate_001"])


def test_mutation_cap_is_applied_before_the_expensive_steps(stubbed, config):
    config.dq_sequence_liabilities = []
    config.max_mutations = 0
    pipeline(config)

    output = pd.read_csv(config.output_directory / "output.csv").set_index("name")
    assert (output.discarded_by.drop("parent") == "mutation count").all()
    # Discarded before folding, so no structure was ever predicted for them.
    assert output.sap_total.drop("parent").isna().all()
