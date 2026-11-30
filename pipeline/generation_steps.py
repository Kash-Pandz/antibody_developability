from loguru import logger
from generate_candidates import run_abmpnn
from pipeline.utils.data_classes import CandidateData, RunConfig

def generate_candidates(parent: CandidateData, config: RunConfig) -> list[CandidateData]:
    """
    Run AbMPNN on the parent structure to produce sequence candidates. The parent
    is kept as the first candidate so every metric has a baseline.
    """
    sequences = run_abmpnn(
        parent.antibody_structure,
        config.output_directory / "design_output",
        num_seqs=config.num_sequences,
        sampling_temp=config.sampling_temperature,
        seed=config.seed,
        regions=config.regions,
        batch_size=config.design_batch_size,
        model_path=config.abmpnn_weights,
        code_dir=config.proteinmpnn_dir,
    )
    
    candidates = [parent]
    for idx, sequence in enumerate(sequences, start=1):
        if (
            sequence["heavy_sequence"] == parent.heavy_sequence
            and sequence["light_sequence"] == parent.light_sequence
        ):
            continue
        candidates.append(
            CandidateData(
                heavy_sequence=sequence["heavy_sequence"],
                light_sequence=sequence["light_sequence"],
                name=f"candidate_{idx:03d}",
                design_score=sequence["score"],
                mutations=sequence["mutations"],
            )
        )

    logger.info(f"AbMPNN produced {len(candidates) - 1} candidates.")
    return candidates
