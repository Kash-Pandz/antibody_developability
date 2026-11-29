from pathlib import Path

import numpy as np
import pandas as pd

from abb2_pred import predict_fv
from sap import calculate_sap
from structure_liabilities import evaluate_tap_with_flags
from pipeline.utils.data_classes import CandidateData, RunConfig


def run_abb2(candidate: CandidateData, config: RunConfig) -> CandidateData:
    """Predict the Fv structure with ABodyBuilder2, save it and record the path."""
    if candidate.antibody_structure is not None and Path(
        candidate.antibody_structure
    ).exists():
        return candidate

    output_path = (
        config.output_directory / "antibody_models" / f"{candidate.name}_model.pdb"
    )
    predict_fv(candidate.heavy_sequence, candidate.light_sequence, output_path)
    candidate.antibody_structure = output_path.resolve()
    return candidate


def run_tap(candidate: CandidateData, config: RunConfig) -> CandidateData:
    """Calculate the five TAP metrics and their flags."""
    candidate.tap_metrics = evaluate_tap_with_flags(str(candidate.antibody_structure))
    return candidate


def run_sap(candidate: CandidateData, config: RunConfig) -> CandidateData:
    """Calculate spatial aggregation propensity, writing per-residue values to file."""
    chains, positions, insertions, resnames, sap = calculate_sap(
        str(candidate.antibody_structure), radius=config.sap_radius
    )

    pd.DataFrame(
        {
            "chain": chains,
            "imgt": positions,
            "ins": [i.strip() for i in insertions],
            "resname": resnames,
            "sap": sap,
        }
    ).to_csv(config.output_directory / "sap" / f"{candidate.name}_sap.csv", index=False)

    candidate.sap_total = float(np.sum(sap[sap > 0]))
    candidate.sap_max = float(np.max(sap))
    return candidate
