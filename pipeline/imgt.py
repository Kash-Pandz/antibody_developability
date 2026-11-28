"""
IMGT region definitions.
"""

from __future__ import annotations

# Inclusive IMGT position bounds for the three CDRs.
IMGT_CDR: dict[str, tuple[int, int]] = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}

# Vernier zone positions, per chain class.
IMGT_VERNIER: dict[str, set[int]] = {
    "heavy": {2, 28, 29, 30, 35, 52, 53, 54, 76, 78, 80, 82, 87, 105, 106, 118},
    "light": {2, 4, 41, 42, 52, 53, 54, 55, 78, 80, 82, 83, 85, 118},
}


def chain_class(chain_id: str | None) -> str:
    """Map a chain identifier to ``"heavy"``, ``"light"`` or ``""``."""
    chain = (chain_id or "").lower()
    if chain.startswith("h"):
        return "heavy"
    if chain.startswith("l") or chain in {"k", "kappa", "lambda"}:
        return "light"
    return ""
