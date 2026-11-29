from sequence_liabilities import scan_domains
from sequence_properties import PHYSIOLOGICAL_PH, fv_properties
from pipeline.utils.anarci_utils import number_fv
from pipeline.utils.data_classes import CandidateData, RunConfig


def sequence_liability_check(
    candidate: CandidateData, config: RunConfig
) -> CandidateData:
    """Scan a candidate's sequences for liability motifs."""
    domains = number_fv(
        candidate.name, candidate.heavy_sequence, candidate.light_sequence
    )
    candidate.sequence_liabilities = scan_domains(domains)
    return candidate


def sequence_property_check(
    candidate: CandidateData, config: RunConfig
) -> CandidateData:
    """
    Compute pI, net charge and related sequence-derived properties.

    Runs before folding, so these are the only metrics available for a
    candidate discarded at the sequence stage.
    """
    candidate.sequence_properties = fv_properties(
        candidate.heavy_sequence,
        candidate.light_sequence,
        ph_values=(config.formulation_ph, PHYSIOLOGICAL_PH),
        formulation_ph=config.formulation_ph,
    )
    return candidate
