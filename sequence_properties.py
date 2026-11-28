"""
General sequence properties.
"""

from __future__ import annotations

import argparse

from loguru import logger


FORMULATION_PH = 6.0
PHYSIOLOGICAL_PH = 7.4
CANONICAL_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _ph_label(ph: float) -> str:
    """Column-safe label for a pH, e.g. 7.4 -> ``"7_4"``."""
    return f"{ph:g}".replace(".", "_")


def chain_properties(
    sequence: str,
    ph_values: tuple[float, ...] = (FORMULATION_PH, PHYSIOLOGICAL_PH),
) -> dict:
    """
    Physicochemical properties of one chain.

    Args:
        sequence: single-letter amino acid sequence
        ph_values: pH values to report net charge at

    Returns:
        dict of property name to value

    Raises:
        ValueError: on a non-canonical residue, naming it, rather than letting
            Biopython fail on an unrelated-looking KeyError
    """
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    sequence = sequence.strip().upper()
    unexpected = sorted(set(sequence) - CANONICAL_RESIDUES)
    if unexpected:
        raise ValueError(
            f"Non-canonical residue(s) {unexpected} in sequence; "
            f"physicochemical properties need the 20 canonical amino acids."
        )

    analysis = ProteinAnalysis(sequence)

    properties = {
        "length": len(sequence),
        "molecular_weight": float(analysis.molecular_weight()),
        "pi": float(analysis.isoelectric_point()),
        "gravy": float(analysis.gravy()),
        "aromaticity": float(analysis.aromaticity()),
        "instability_index": float(analysis.instability_index()),
    }
    for ph in ph_values:
        properties[f"charge_ph{_ph_label(ph)}"] = float(analysis.charge_at_pH(ph))

    reduced, _oxidised = analysis.molar_extinction_coefficient()
    properties["extinction_280_reduced"] = float(reduced)
    return properties


def fv_properties(
    heavy_sequence: str,
    light_sequence: str,
    ph_values: tuple[float, ...] = (FORMULATION_PH, PHYSIOLOGICAL_PH),
    formulation_ph: float = FORMULATION_PH,
) -> dict:
    """
    Properties of both chains and of the Fv, flattened for one CSV row.

    Args:
        heavy_sequence: VH sequence
        light_sequence: VL sequence
        ph_values: pH values to report net charge at
        formulation_ph: pH for the net-charge sign and charge asymmetry; must
            be among ``ph_values``

    Returns:
        flat dict, keys prefixed ``vh_``, ``vl_`` and ``fv_``

    Raises:
        ValueError: if ``formulation_ph`` is not in ``ph_values``
    """
    if formulation_ph not in ph_values:
        raise ValueError(
            f"formulation_ph {formulation_ph} must be one of ph_values "
            f"{ph_values} for the derived charge values to be computable."
        )

    heavy = chain_properties(heavy_sequence, ph_values)
    light = chain_properties(light_sequence, ph_values)
    whole = chain_properties(heavy_sequence + light_sequence, ph_values)

    properties: dict = {}
    for prefix, values in (("vh", heavy), ("vl", light), ("fv", whole)):
        for name, value in values.items():
            properties[f"{prefix}_{name}"] = value

    charge_key = f"charge_ph{_ph_label(formulation_ph)}"

    properties["vh_vl_charge_asymmetry"] = (
        heavy[charge_key] - light[charge_key]
    )

    properties["fv_net_positive_at_formulation_ph"] = whole[charge_key] > 0.0
    properties["formulation_ph"] = formulation_ph
    return properties


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequence-derived physicochemical properties of an Fv."
    )
    parser.add_argument("--heavy", required=True, help="VH sequence")
    parser.add_argument("--light", required=True, help="VL sequence")
    parser.add_argument(
        "--formulation-ph",
        type=float,
        default=FORMULATION_PH,
        help=f"pH for the charge asymmetry and net-charge sign (default {FORMULATION_PH})",
    )
    args = parser.parse_args()

    properties = fv_properties(
        args.heavy,
        args.light,
        ph_values=(args.formulation_ph, PHYSIOLOGICAL_PH),
        formulation_ph=args.formulation_ph,
    )
    width = max(len(name) for name in properties)
    for name, value in properties.items():
        rendered = f"{value:.3f}" if isinstance(value, float) else str(value)
        print(f"{name:<{width}}  {rendered}")

    if not properties["fv_net_positive_at_formulation_ph"]:
        logger.warning(
            f"Fv is not net positive at pH {args.formulation_ph}, so the "
            f"charge-patch premise for self-association does not hold for it "
            f"in the usual direction."
        )


if __name__ == "__main__":
    main()
