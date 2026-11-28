from biotite.sequence import ProteinSequence
from biotite.sequence.align import SubstitutionMatrix, align_optimal, get_codes
from loguru import logger

from pipeline.utils.data_classes import CandidateData, RunConfig


MINIMUM_RESOLVABLE_DDG = {"threaded": 0.5, "grafted": 8.0}

# Affine gap penalty for the mutation-count alignment.
_GAP_PENALTY = (-10, -1)
_PROTEIN_MATRIX = SubstitutionMatrix.std_protein_matrix()


def liability_identity(liability: dict) -> str:
    """
    Identity of a liability, used to tell a candidate's liabilities from the parent's.

    Returns:
        kind, chain and IMGT position as a single string
    """
    return f"{liability['kind']}-{liability['chain']}{liability['imgt']}"


def count_mutations(candidate: CandidateData, config: RunConfig) -> int:
    """
    Number of positions at which the candidate differs from the parent.

    Returns:
        mutation count: substitutions plus one per inserted or deleted residue
    """
    count = 0
    for candidate_sequence, parent_sequence in (
        (candidate.heavy_sequence, config.heavy_sequence),
        (candidate.light_sequence, config.light_sequence),
    ):
        if candidate_sequence == parent_sequence:
            continue

        alignment = align_optimal(
            ProteinSequence(parent_sequence),
            ProteinSequence(candidate_sequence),
            _PROTEIN_MATRIX,
            gap_penalty=_GAP_PENALTY,
            terminal_penalty=True,
        )[0]

        # get_codes marks a gap as -1, so an unequal column is either a
        # substitution or an indel; a terminal truncation counts one per
        # residue lost, which is what the length-change behaviour used to give.
        parent_codes, candidate_codes = get_codes(alignment)
        count += sum(
            1
            for parent_code, candidate_code in zip(parent_codes, candidate_codes)
            if parent_code != candidate_code
        )
    return count


def sequence_liability_filter(candidate: CandidateData, config: RunConfig) -> bool:
    """
    Discard candidates that introduce a disqualifying liability the parent lacked.

    Returns:
        True if the candidate should be discarded
    """
    if candidate.parent:
        return False

    for liability in candidate.sequence_liabilities:
        if liability["kind"] not in config.dq_sequence_liabilities:
            continue
        if liability_identity(liability) in config.parent_liabilities:
            continue
        return True
    return False


def mutation_count_filter(candidate: CandidateData, config: RunConfig) -> bool:
    """
    Discard candidates carrying more mutations than the campaign allows.

    Returns:
        True if the candidate should be discarded
    """
    if candidate.parent or config.max_mutations is None:
        return False

    return count_mutations(candidate, config) > config.max_mutations


def tap_filter(candidate: CandidateData, config: RunConfig) -> bool:
    """
    Discard candidates with a red TAP flag, if the campaign opts in.

    Returns:
        True if the candidate should be discarded
    """
    if candidate.parent or not config.discard_red_tap:
        return False

    return candidate.tap_metrics.get("overall_flag") == "red"


def binding_filter(candidate: CandidateData, config: RunConfig) -> bool:
    """
    Discard candidates that lose more binding energy than the budget allows.

    Returns:
        True if the candidate should be discarded
    """
    if candidate.parent or config.max_binding_loss is None:
        return False

    if candidate.binding_ddg is None:
        return False

    floor = MINIMUM_RESOLVABLE_DDG.get(candidate.binding_method, 0.0)
    budget = max(config.max_binding_loss, floor)

    if budget > config.max_binding_loss:
        # Grafted candidates are rare by construction -- only indels take that
        # path -- so this does not flood the log.
        logger.info(
            f"{candidate.name}: binding budget raised from "
            f"{config.max_binding_loss} to {budget} REU, the noise floor of "
            f"the {candidate.binding_method} path."
        )

    return candidate.binding_ddg > budget
