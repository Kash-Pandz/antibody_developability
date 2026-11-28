import typing as t
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class CandidateData:
    """ """

    heavy_sequence: str
    light_sequence: str
    name: str
    parent: bool = False
    design_score: t.Optional[float] = None
    mutations: t.Optional[str] = None
    discarded_by: t.Optional[str] = None
    antibody_structure: t.Optional[Path] = None
    sequence_liabilities: list[dict] = field(default_factory=lambda: [])
    sequence_properties: dict = field(default_factory=lambda: {})
    tap_metrics: dict = field(default_factory=lambda: {})
    sap_total: t.Optional[float] = None
    sap_max: t.Optional[float] = None
    binding_score: t.Optional[float] = None
    binding_ddg: t.Optional[float] = None
    binding_sd: t.Optional[float] = None
    binding_method: t.Optional[str] = None
    dg_separated: t.Optional[float] = None
    dg_separated_ddg: t.Optional[float] = None
    stability_score: t.Optional[float] = None
    stability_ddg: t.Optional[float] = None
    vh_vl_interface: t.Optional[float] = None
    vh_vl_ddg: t.Optional[float] = None
    rank: t.Optional[int] = None
    pareto_layer: t.Optional[int] = None
    decision: t.Optional[str] = None
    decision_reasons: t.Optional[str] = None


@dataclass
class RunConfig:
    """ """

    heavy_sequence: str
    light_sequence: str
    output_directory: Path
    num_sequences: int = 20
    sampling_temperature: float = 0.2
    seed: int = 42
    abmpnn_weights: t.Optional[str] = None
    proteinmpnn_dir: t.Optional[str] = None
    design_batch_size: t.Optional[int] = None
    regions: list[str] = field(default_factory=lambda: ["CDR1", "CDR2", "CDR3"])
    dq_sequence_liabilities: list[str] = field(
        default_factory=lambda: ["unpaired_Cys", "glycosylation"]
    )
    discard_red_tap: bool = False
    sap_radius: float = 5.0
    formulation_ph: float = 6.0
    max_mutations: t.Optional[int] = None
    top_n: t.Optional[int] = None
    parent_liabilities: list[str] = field(default_factory=lambda: [])
    complex_structure: t.Optional[Path] = None
    heavy_chain_in_complex: str = "H"
    light_chain_in_complex: str = "L"
    antigen_chains: str = "A"
    repack_radius: float = 10.0
    binding_seeds: int = 3
    max_binding_loss: t.Optional[float] = None
    campaign_objective: str = "binding"
    device: str = "cuda"
    grafting: str = "indels"
    parent_structure: t.Optional[Path] = None


    def __post_init__(self):
        from pipeline.ranking import CAMPAIGN_OBJECTIVES

        if self.campaign_objective not in CAMPAIGN_OBJECTIVES:
            raise ValueError(
                f"campaign_objective must be one of "
                f"{sorted(CAMPAIGN_OBJECTIVES)}, not {self.campaign_objective!r}"
            )

        if self.grafting not in ("never", "indels", "all"):
            raise ValueError(
                f"grafting must be never, indels or all, not {self.grafting!r}"
            )

        self.output_directory.mkdir(parents=True, exist_ok=True)
        (self.output_directory / "antibody_models").mkdir(exist_ok=True)
        (self.output_directory / "design_output").mkdir(exist_ok=True)
        (self.output_directory / "sap").mkdir(exist_ok=True)
        (self.output_directory / "grafted").mkdir(exist_ok=True)


def delta(value: t.Optional[float], reference: t.Optional[float]) -> t.Optional[float]:
    """
    Difference against the parent, or None if either one is missing.

    Returns:
        value - reference
    """
    if value is None or reference is None:
        return None
    return value - reference


def save_output(candidates: list[CandidateData], config: RunConfig) -> None:
    parent = next((candidate for candidate in candidates if candidate.parent), None)

    row_dicts = []
    for candidate in candidates:
        row_dict = {
            "name": candidate.name,
            "parent": candidate.parent,
            "rank": candidate.rank,
            "decision": candidate.decision,
            "decision_reasons": candidate.decision_reasons,
            "pareto_layer": candidate.pareto_layer,
            "design_score": candidate.design_score,
            "mutations": candidate.mutations,
            "discarded_by": candidate.discarded_by,
            "heavy_sequence": candidate.heavy_sequence,
            "light_sequence": candidate.light_sequence,
            "sap_total": candidate.sap_total,
            "sap_max": candidate.sap_max,
            "binding_score": candidate.binding_score,
            "binding_ddg": candidate.binding_ddg,
            "binding_sd": candidate.binding_sd,
            "binding_method": candidate.binding_method,
            "dg_separated": candidate.dg_separated,
            "dg_separated_ddg": candidate.dg_separated_ddg,
            "stability_score": candidate.stability_score,
            "stability_ddg": candidate.stability_ddg,
            "vh_vl_interface": candidate.vh_vl_interface,
            "vh_vl_ddg": candidate.vh_vl_ddg,
        }

        row_dict.update(candidate.sequence_properties)

        liability_str = ""
        for liability in candidate.sequence_liabilities:
            liability_str += f"{liability['kind']}-{liability['motif']}-{liability['chain']}{liability['imgt']}|"
        row_dict["sequence_liabilities"] = liability_str

        for metric, value in candidate.tap_metrics.items():
            # cdr_lengths is a per-CDR breakdown; total_cdr_length already covers it
            if isinstance(value, dict):
                continue
            row_dict[f"TAP-{metric}"] = value


        if parent is not None:
            row_dict["delta_sap_total"] = delta(candidate.sap_total, parent.sap_total)
            row_dict["delta_sap_max"] = delta(candidate.sap_max, parent.sap_max)

            for name, value in parent.sequence_properties.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if "charge" in name or name.endswith("_pi"):
                    row_dict[f"delta_{name}"] = delta(
                        candidate.sequence_properties.get(name), value
                    )
            for metric, value in parent.tap_metrics.items():
                if isinstance(value, dict) or not isinstance(value, (int, float)):
                    continue
                row_dict[f"delta_TAP-{metric}"] = delta(
                    candidate.tap_metrics.get(metric), value
                )

        row_dicts.append(row_dict)

    pd.DataFrame(row_dicts).to_csv(config.output_directory / "output.csv", index=False)
