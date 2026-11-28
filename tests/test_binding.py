from pathlib import Path

import pytest
import torch

from pipeline.binding_steps import find_mutations
from pipeline.filter_steps import binding_filter
from pipeline.utils.data_classes import CandidateData, RunConfig

HEAVY = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
         "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS")
LIGHT = ("DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
         "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK")
# Resolved from this file, not the working directory, so the suite does
# not depend on being invoked from the repository root.
COMPLEX = Path(__file__).parent.parent / "example" / "trastuzumab.pdb"

gpu_only = pytest.mark.skipif(
    not torch.cuda.is_available() or not COMPLEX.exists(),
    reason="needs CUDA and the parent complex",
)


# --- mutation mapping ------------------------------------------------------

def test_no_difference_gives_no_mutations():
    assert find_mutations("ACDE", "ACDE", [10, 11, 12, 13]) == {}


def test_single_mutation_maps_to_its_block():
    assert find_mutations("ACDE", "AWDE", [10, 11, 12, 13]) == {11: "TRP"}


def test_multiple_mutations():
    assert find_mutations("ACDE", "AWDK", [10, 11, 12, 13]) == {11: "TRP", 13: "LYS"}


def test_length_mismatch_is_rejected():
    # An indel cannot be mapped onto the parent complex by position.
    with pytest.raises(ValueError, match="cannot be mapped"):
        find_mutations("ACDE", "ACD", [10, 11, 12, 13])


# --- filter ----------------------------------------------------------------

def _candidate(ddg, parent=False):
    return CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="c",
        parent=parent, binding_ddg=ddg,
    )


def _config(**kwargs):
    return RunConfig(
        heavy_sequence=HEAVY, light_sequence=LIGHT,
        output_directory=Path("/tmp/abdev_test_cfg"),
        # The raw deposited file, not an ingested one: it uses B/A/C where
        # pipeline.complex_io would normalise to H/L/A.
        heavy_chain_in_complex="B",
        light_chain_in_complex="A",
        antigen_chains="C",
        **kwargs,
    )


def test_filter_is_off_by_default():
    assert binding_filter(_candidate(99.0), _config()) is False


def test_filter_discards_a_large_loss():
    assert binding_filter(_candidate(5.0), _config(max_binding_loss=2.0)) is True


def test_filter_keeps_a_small_loss():
    assert binding_filter(_candidate(1.0), _config(max_binding_loss=2.0)) is False


def test_filter_keeps_improved_binding():
    assert binding_filter(_candidate(-3.0), _config(max_binding_loss=2.0)) is False


def test_filter_never_discards_the_parent():
    assert binding_filter(_candidate(99.0, parent=True), _config(max_binding_loss=2.0)) is False


def test_filter_keeps_candidates_without_a_score():
    # The binding step failed; let the failure path label it, not this filter.
    assert binding_filter(_candidate(None), _config(max_binding_loss=2.0)) is False


# --- against the real complex ----------------------------------------------

@gpu_only
def test_variable_domains_map_onto_the_complex():
    from pipeline.utils.tmol_utils import load_complex

    context = load_complex(COMPLEX, "B", "A", "C", HEAVY, LIGHT, "cuda")
    assert len(context.heavy_blocks) == len(HEAVY)
    assert len(context.light_blocks) == len(LIGHT)
    assert int(context.antibody_mask.sum()) == 434
    assert int(context.antigen_mask.sum()) == 581


@gpu_only
def test_wrong_chain_assignment_is_rejected():
    from pipeline.utils.tmol_utils import load_complex

    # Heavy and light swapped: the sequences no longer prefix their chains.
    with pytest.raises(ValueError, match="does not start with"):
        load_complex(COMPLEX, "A", "B", "C", HEAVY, LIGHT, "cuda")


@gpu_only
def test_parent_scores_without_mutations():
    from pipeline.binding_steps import binding_ddg

    candidate = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="parent", parent=True
    )
    result = binding_ddg(candidate, _config(complex_structure=COMPLEX, binding_seeds=1))
    assert result.binding_ddg == 0.0
    assert result.binding_score < 0  # a real interface is favourable


@gpu_only
def test_paratope_knockout_costs_binding():
    from pipeline.binding_steps import binding_ddg

    # VH Y104 contributes about -4 REU to the interface; removing it must cost
    # clearly more than the ~0.7 REU seed noise of a single-seed estimate.
    knockout = CandidateData(
        heavy_sequence=HEAVY[:104] + "A" + HEAVY[105:],
        light_sequence=LIGHT, name="Y104A",
    )
    result = binding_ddg(knockout, _config(complex_structure=COMPLEX, binding_seeds=2))
    assert result.binding_ddg > 2.0


# --- dG_separated, stability and the VH-VL interface -----------------------

@gpu_only
def test_translating_the_antigen_reproduces_the_interaction_energy():
    import tmol.ops as ops
    import torch as _torch

    from pipeline.utils.tmol_utils import (
        SEPARATION_DISTANCE, load_complex, total_energy,
    )

    # Every beta2016 term is short-ranged or one-body, so bound minus unbound over
    # unrepacked coordinates must agree with the block-pair interaction energy.
    # If a long-range term is ever added, this is what catches it.
    context = load_complex(COMPLEX, "B", "A", "C", HEAVY, LIGHT, "cuda")
    bound = total_energy(context, context.pose)

    unbound_pose = context.pose.clone_sharing_topology()
    unbound_pose.coords[context.antigen_atom_mask] += _torch.tensor(
        [SEPARATION_DISTANCE, 0.0, 0.0], device=unbound_pose.coords.device
    )
    by_translation = bound - total_energy(context, unbound_pose)

    by_block_pair = float(
        ops.calculate_block_pair_ddg(
            context.pose, context.antibody_mask, context.antigen_mask,
            sfxn=context.sfxn, minimize=False,
        ).sum()
    )
    assert by_translation == pytest.approx(by_block_pair, abs=0.1)


@gpu_only
def test_interface_blocks_cover_both_partners():
    from pipeline.utils.tmol_utils import load_complex

    # The antigen's interface side relaxes on separation too, so it has to be in
    # the repacked set; an antibody-only shell would bias dG_separated.
    context = load_complex(COMPLEX, "B", "A", "C", HEAVY, LIGHT, "cuda")
    interface = context.interface_mask
    assert int((interface & context.antibody_mask).sum()) > 0
    assert int((interface & context.antigen_mask).sum()) > 0


@gpu_only
def test_parent_dg_separated_is_favourable():
    from pipeline.binding_steps import binding_ddg

    candidate = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="parent", parent=True
    )
    result = binding_ddg(candidate, _config(complex_structure=COMPLEX, binding_seeds=1))

    assert result.dg_separated < 0  # a real interface is favourable
    assert result.dg_separated_ddg == 0.0
    assert result.stability_ddg == 0.0
    assert result.vh_vl_ddg == 0.0
    assert result.vh_vl_interface < 0  # so is a real VH-VL pairing


@gpu_only
def test_paratope_knockout_costs_dg_separated_too():
    from pipeline.binding_steps import binding_ddg

    # The same knockout that costs ~5.6 REU of interface energy must also read as
    # a loss on dG_separated, which repacks the unbound state rather than scoring
    # the bound pose alone.
    knockout = CandidateData(
        heavy_sequence=HEAVY[:104] + "A" + HEAVY[105:],
        light_sequence=LIGHT, name="Y104A",
    )
    result = binding_ddg(knockout, _config(complex_structure=COMPLEX, binding_seeds=1))
    assert result.dg_separated_ddg > 1.0


# --- binding budget vs the scoring path's noise floor ----------------------

def test_a_tight_budget_is_raised_to_the_grafted_noise_floor():
    """
    Threaded and grafted scores are not on the same scale: sd ~0.5 REU against
    ~2.8 with a range of 6.46. A budget of 2.0 REU applied to a grafted score
    discards on fold noise, and specifically on the indel candidates grafting
    exists to rescue.
    """
    from pipeline.filter_steps import MINIMUM_RESOLVABLE_DDG, binding_filter

    config = _config(complex_structure=COMPLEX, max_binding_loss=2.0)

    grafted = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="g",
        binding_ddg=3.0, binding_method="grafted",
    )
    threaded = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="t",
        binding_ddg=3.0, binding_method="threaded",
    )

    assert binding_filter(threaded, config) is True, "2.0 REU budget holds when resolvable"
    assert binding_filter(grafted, config) is False, "3 REU is inside grafted noise"
    assert MINIMUM_RESOLVABLE_DDG["grafted"] > MINIMUM_RESOLVABLE_DDG["threaded"]


def test_a_grafted_candidate_past_its_noise_floor_is_still_discarded():
    """Raising the budget must not disable the gate."""
    from pipeline.filter_steps import binding_filter

    config = _config(complex_structure=COMPLEX, max_binding_loss=2.0)
    hopeless = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="g",
        binding_ddg=25.0, binding_method="grafted",
    )
    assert binding_filter(hopeless, config) is True


def test_a_generous_budget_is_not_lowered():
    """The floor is a minimum, never a cap."""
    from pipeline.filter_steps import binding_filter

    config = _config(complex_structure=COMPLEX, max_binding_loss=20.0)
    candidate = CandidateData(
        heavy_sequence=HEAVY, light_sequence=LIGHT, name="t",
        binding_ddg=15.0, binding_method="threaded",
    )
    assert binding_filter(candidate, config) is False
