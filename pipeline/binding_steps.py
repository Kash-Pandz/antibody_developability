from pathlib import Path

import numpy as np
from biotite.sequence import ProteinSequence
from loguru import logger

from pipeline.grafting import graft_fv_onto_complex
from pipeline.structure_steps import run_abb2
from pipeline.utils.data_classes import CandidateData, RunConfig
from pipeline.utils.tmol_utils import (
    interface_score,
    load_complex,
    repacked_interface_score,
    separated_state_energies,
    vh_vl_interface_score,
)


def find_mutations(
    parent_sequence: str, candidate_sequence: str, blocks: list[int]
) -> dict[int, str]:
    """
    Locate the positions where a candidate differs from the parent.

    Args:
        blocks: block index in the complex for each position of the parent sequence

    Returns:
        block index -> three letter code of the candidate residue
    """
    if len(parent_sequence) != len(candidate_sequence):
        raise ValueError(
            f"Candidate length {len(candidate_sequence)} differs from parent "
            f"{len(parent_sequence)}; positions cannot be mapped onto the complex"
        )

    return {
        blocks[i]: ProteinSequence.convert_letter_1to3(candidate_sequence[i])
        for i in range(len(parent_sequence))
        if parent_sequence[i] != candidate_sequence[i]
    }


def record_separated_metrics(
    candidate: CandidateData,
    context,
    mutations: dict[int, str],
    config: RunConfig,
) -> None:
    """
    Record dG_separated, unbound-state stability and the VH-VL interface score.

    Args:
        mutations: block index -> three letter code

    Returns:
        None; the candidate is modified in place
    """
    bound, unbound, pose = separated_state_energies(
        context, mutations, config.repack_radius, seed=0
    )
    candidate.dg_separated = bound - unbound
    candidate.stability_score = unbound
    candidate.vh_vl_interface = vh_vl_interface_score(context, pose)

    if not mutations:
        candidate.dg_separated_ddg = 0.0
        candidate.stability_ddg = 0.0
        candidate.vh_vl_ddg = 0.0
        return

    baseline = {block: None for block in mutations}
    ref_bound, ref_unbound, ref_pose = separated_state_energies(
        context, baseline, config.repack_radius, seed=0
    )
    candidate.dg_separated_ddg = (bound - unbound) - (ref_bound - ref_unbound)
    candidate.stability_ddg = unbound - ref_unbound
    candidate.vh_vl_ddg = candidate.vh_vl_interface - vh_vl_interface_score(
        context, ref_pose
    )


def grafted_binding_ddg(candidate: CandidateData, config: RunConfig) -> CandidateData:
    """Score a candidate by grafting its predicted Fv into the reference complex."""
    if candidate.antibody_structure is None:
        candidate = run_abb2(candidate, config)

    candidate.binding_score = graft_and_score(
        candidate.antibody_structure,
        candidate.heavy_sequence,
        candidate.light_sequence,
        candidate.name,
        config,
    )
    parent_score = graft_and_score(
        config.parent_structure,
        config.heavy_sequence,
        config.light_sequence,
        "parent",
        config,
    )
    candidate.binding_ddg = candidate.binding_score - parent_score
    candidate.binding_method = "grafted"

    logger.info(
        f"{candidate.name}: length differs from parent, scored by grafting; "
        f"binding ddG {candidate.binding_ddg:+.2f} REU "
        f"(not comparable with threaded scores)"
    )
    return candidate


def graft_and_score(
    structure_path: Path,
    heavy_sequence: str,
    light_sequence: str,
    name: str,
    config: RunConfig,
) -> float:
    """
    Graft a predicted Fv into the reference complex and score the interface.

    Args:
        structure_path: predicted Fv
        name: used for the grafted file's name

    Returns:
        interface score in Rosetta energy units
    """
    grafted = graft_fv_onto_complex(
        structure_path,
        config.complex_structure,
        config.heavy_chain_in_complex,
        config.light_chain_in_complex,
        config.antigen_chains,
        config.output_directory / "grafted" / f"{name}_complex.pdb",
    )
    context = load_complex(
        grafted,
        config.heavy_chain_in_complex,
        config.light_chain_in_complex,
        config.antigen_chains,
        heavy_sequence,
        light_sequence,
        config.device,
        config.repack_radius,
    )
    return repacked_interface_score(context)


def binding_ddg(candidate: CandidateData, config: RunConfig) -> CandidateData:
    """Score the candidate's antibody-antigen interface relative to the parent."""
    same_length = len(candidate.heavy_sequence) == len(config.heavy_sequence) and len(
        candidate.light_sequence
    ) == len(config.light_sequence)

    if config.grafting == "all" or (config.grafting == "indels" and not same_length):
        return grafted_binding_ddg(candidate, config)

    context = load_complex(
        config.complex_structure,
        config.heavy_chain_in_complex,
        config.light_chain_in_complex,
        config.antigen_chains,
        config.heavy_sequence,
        config.light_sequence,
        config.device,
        config.repack_radius,
    )

    mutations = {
        **find_mutations(
            config.heavy_sequence, candidate.heavy_sequence, context.heavy_blocks
        ),
        **find_mutations(
            config.light_sequence, candidate.light_sequence, context.light_blocks
        ),
    }

    if not mutations:
        candidate.binding_score = interface_score(
            context, {}, config.repack_radius, seed=0
        )
        candidate.binding_ddg = 0.0
        candidate.binding_method = "threaded"
        record_separated_metrics(candidate, context, {}, config)
        return candidate

    # Averaged over seeds because the rotamer annealer is stochastic; a single
    # seed carries about 0.7 REU of noise.
    baseline = {block: None for block in mutations}
    parent_scores = [
        interface_score(context, baseline, config.repack_radius, seed)
        for seed in range(config.binding_seeds)
    ]
    mutant_scores = [
        interface_score(context, mutations, config.repack_radius, seed)
        for seed in range(config.binding_seeds)
    ]

    candidate.binding_score = float(np.mean(mutant_scores))
    candidate.binding_ddg = float(np.mean(mutant_scores) - np.mean(parent_scores))
    candidate.binding_sd = float(np.std(mutant_scores, ddof=1)) if config.binding_seeds > 1 else None
    candidate.binding_method = "threaded"

    record_separated_metrics(candidate, context, mutations, config)

    logger.info(
        f"{candidate.name}: {len(mutations)} mutation(s), "
        f"binding ddG {candidate.binding_ddg:+.2f} REU"
    )
    return candidate
