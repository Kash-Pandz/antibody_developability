import sys
import typing as t

from loguru import logger

from pipeline.binding_steps import binding_ddg
from pipeline.filter_steps import (
    binding_filter,
    liability_identity,
    mutation_count_filter,
    sequence_liability_filter,
    tap_filter,
)
from pipeline.generation_steps import generate_candidates
from pipeline.ranking import rank_candidates
from pipeline.sequence_steps import sequence_liability_check, sequence_property_check
from pipeline.structure_steps import (
    run_abb2,
    run_sap,
    run_tap,
)
from pipeline.utils.data_classes import CandidateData, RunConfig, save_output


def filtering_step(
    input_data: list[CandidateData],
    step_name: str,
    criterion_function: t.Callable,
    config: RunConfig,
) -> list[CandidateData]:
    """
    General framework for a step that performs filtering of the input data, labelling
    datapoints as discarded if they fail to pass a filter criterion.

    Args:
        criterion_function: Function mapping CandidateData -> bool
    """
    output_data: list[CandidateData] = []
    filter_count = 0

    for candidate in input_data:
        if candidate.discarded_by is None:
            if criterion_function(candidate, config):
                candidate.discarded_by = step_name
                filter_count += 1
        output_data.append(candidate)

    logger.info(f"{filter_count} datapoints discarded during step {step_name}.")
    return output_data


def computation_step(
    input_data: list[CandidateData], computation_function: t.Callable, config: RunConfig
) -> list[CandidateData]:
    """
    General framework for a step that performs computation on the input data,
    manipulating one or more of the dataclass fields.

    Args:
        computation_function: Function mapping CandidateData -> CandidateData
    """
    output_data: list[CandidateData] = []

    for candidate in input_data:
        if candidate.discarded_by is None:
            try:
                candidate = computation_function(candidate, config)
            except Exception as exc:
                # One bad candidate should not abort a run of twenty.
                logger.warning(f"{candidate.name} failed: {exc}")
                candidate.discarded_by = f"{computation_function.__name__} failure"
        output_data.append(candidate)

    return output_data


def pipeline(config: RunConfig) -> None:
    """
    Run pipeline.
    """
    logger.remove()
    logger.add(
        sys.stdout,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="INFO",
    )

    parent = CandidateData(
        heavy_sequence=config.heavy_sequence,
        light_sequence=config.light_sequence,
        name="parent",
        parent=True,
    )

    logger.info("Predicting parent structure")
    parent = run_abb2(parent, config)

    config.parent_structure = parent.antibody_structure

    logger.info("Generating candidates with AbMPNN")
    candidates = generate_candidates(parent, config)

    logger.info("Filtering by mutation count")
    candidates = filtering_step(
        candidates, "mutation count", mutation_count_filter, config
    )

    logger.info("Identifying sequence liabilities")
    candidates = computation_step(candidates, sequence_liability_check, config)

    logger.info("Computing sequence properties")
    candidates = computation_step(candidates, sequence_property_check, config)

    config.parent_liabilities = [
        liability_identity(liability) for liability in parent.sequence_liabilities
    ]
    if config.parent_liabilities:
        logger.info(
            f"Parent carries {len(config.parent_liabilities)} liabilities, which "
            f"candidates are not discarded for inheriting."
        )

    logger.info("Filtering by sequence liabilities")
    candidates = filtering_step(
        candidates, "liabilities", sequence_liability_filter, config
    )

    if config.complex_structure is not None:
        logger.info("Scoring antibody-antigen binding")
        candidates = computation_step(candidates, binding_ddg, config)
        logger.info("Filtering by binding")
        candidates = filtering_step(candidates, "binding", binding_filter, config)

    logger.info("Running ABB2")
    candidates = computation_step(candidates, run_abb2, config)

    logger.info("Running TAP")
    candidates = computation_step(candidates, run_tap, config)
    logger.info("Filtering TAP")
    candidates = filtering_step(candidates, "tap", tap_filter, config)

    logger.info("Calculating SAP")
    candidates = computation_step(candidates, run_sap, config)

    if config.complex_structure is not None:
        logger.info("Ranking candidates")
        candidates = rank_candidates(candidates, config)

    save_output(candidates, config)
    logger.info(f"Results written to {config.output_directory / 'output.csv'}")
