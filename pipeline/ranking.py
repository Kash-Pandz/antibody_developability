"""
Classify candidates against the parent, then rank within class.
"""

from loguru import logger

from pipeline.filter_steps import MINIMUM_RESOLVABLE_DDG, liability_identity
from pipeline.utils.data_classes import CandidateData, RunConfig


OBJECTIVES = [
    ("binding_ddg", "binding energy lost against the antigen"),
    ("stability_ddg", "unbound-state energy, as a stability proxy"),
]

CAMPAIGN_OBJECTIVES = {
    "binding": "binding_ddg",
    "stability": "stability_ddg",
}

DECISION_ORDER = ["regressed", "neutral", "improved"]


def dominates(first: list[float], second: list[float]) -> bool:
    """
    Whether one objective vector is at least as good everywhere and better somewhere.

    Returns:
        True if first dominates second
    """
    return all(a <= b for a, b in zip(first, second)) and any(
        a < b for a, b in zip(first, second)
    )


def pareto_layers(objective_vectors: list[list[float]]) -> list[int]:
    """
    Assign each point its non-dominated layer, by repeated peeling of the front.

    Args:
        objective_vectors: one vector per candidate, all minimised

    Returns:
        layer index per candidate, 0 being the first front
    """
    layers = [-1] * len(objective_vectors)
    remaining = set(range(len(objective_vectors)))
    layer = 0

    while remaining:
        front = [
            i
            for i in remaining
            if not any(
                dominates(objective_vectors[j], objective_vectors[i])
                for j in remaining
                if j != i
            )
        ]
        for i in front:
            layers[i] = layer
            remaining.discard(i)
        layer += 1

    return layers


def classify(candidate: CandidateData, config: RunConfig) -> tuple[str, str]:
    """
    Say what a candidate did relative to the parent.

    Args:
        candidate: a candidate carrying binding metrics
        config: supplies the campaign objective and the parent's liabilities

    Returns:
        class
    """
    objective_attribute = CAMPAIGN_OBJECTIVES[config.campaign_objective]
    floor = MINIMUM_RESOLVABLE_DDG.get(candidate.binding_method, 0.0)

    regressions, improvements = [], []

    if candidate.binding_ddg is not None:
        if candidate.binding_ddg > floor:
            regressions.append(f"binding -{candidate.binding_ddg:.2f} REU")
        elif candidate.binding_ddg < -floor:
            improvements.append(f"binding +{-candidate.binding_ddg:.2f} REU")

    gained = sorted(
        {
            liability["kind"]
            for liability in candidate.sequence_liabilities
            if liability_identity(liability) not in config.parent_liabilities
        }
    )
    if gained:
        regressions.append(f"new liabilities {','.join(gained)}")

    candidate_identities = {
        liability_identity(liability)
        for liability in candidate.sequence_liabilities
    }
    removed = [
        identity
        for identity in config.parent_liabilities
        if identity not in candidate_identities
    ]
    if removed:
        improvements.append(f"removed {len(removed)} parent liability(ies)")

    if objective_attribute != "binding_ddg":
        value = getattr(candidate, objective_attribute, None)
        if value is not None:
            if value < -floor:
                improvements.append(f"{objective_attribute} {value:+.2f}")
            elif value > floor:
                regressions.append(f"{objective_attribute} {value:+.2f}")

    if regressions:
        return "regressed", "; ".join(regressions)
    if improvements:
        return "improved", "; ".join(improvements)
    return "neutral", "nothing resolvably changed"


def _distance(first: CandidateData, second: CandidateData) -> int:
    """
    Positions at which two candidates differ, across both chains.

    Args:
        first: a candidate
        second: another candidate

    Returns:
        count of differing positions, or a large number if the lengths differ
    """
    total = 0
    for left, right in (
        (first.heavy_sequence, second.heavy_sequence),
        (first.light_sequence, second.light_sequence),
    ):
        if len(left) != len(right):
            return max(len(left), len(right))
        total += sum(1 for a, b in zip(left, right) if a != b)
    return total


def select_diverse(candidates: list[CandidateData], count: int) -> list[CandidateData]:
    """
    Take a spread-out subset, by farthest-point selection on sequence distance.

    Args:
        candidates: in rank order, best first
        count: how many to keep

    Returns:
        the selected subset, best first
    """
    if count >= len(candidates):
        return candidates

    chosen = [candidates[0]]
    while len(chosen) < count:
        remaining = [c for c in candidates if c not in chosen]
        chosen.append(
            max(remaining, key=lambda c: min(_distance(c, s) for s in chosen))
        )
    # Restore rank order within the selection, so the output still reads best first.
    return [c for c in candidates if c in chosen]


def rank_candidates(
    candidates: list[CandidateData], config: RunConfig
) -> list[CandidateData]:
    """
    Classify the surviving candidates, then rank within class on the objective.
    """
    objective_attribute = CAMPAIGN_OBJECTIVES[config.campaign_objective]

    rankable = [
        candidate
        for candidate in candidates
        if candidate.discarded_by is None
        and not candidate.parent
        and candidate.binding_method == "threaded"
        and all(getattr(candidate, name) is not None for name, _ in OBJECTIVES)
    ]

    grafted = [
        candidate
        for candidate in candidates
        if candidate.discarded_by is None and candidate.binding_method == "grafted"
    ]
    if grafted:
        logger.warning(
            f"{len(grafted)} candidate(s) were scored by grafting and are left "
            f"unranked; their binding scores are not on the scale."
        )

    if not rankable:
        logger.warning("No candidates have the metrics needed for ranking.")
        return candidates

    for candidate in rankable:
        candidate.decision, candidate.decision_reasons = classify(candidate, config)

    # Reported, not decisive.
    layers = pareto_layers(
        [[getattr(c, name) for name, _ in OBJECTIVES] for c in rankable]
    )
    for candidate, layer in zip(rankable, layers):
        candidate.pareto_layer = layer

    ordered = sorted(
        rankable,
        key=lambda c: (
            -DECISION_ORDER.index(c.decision),
            getattr(c, objective_attribute),
        ),
    )
    for position, candidate in enumerate(ordered):
        candidate.rank = position

    counts = {
        name: sum(1 for c in rankable if c.decision == name)
        for name in reversed(DECISION_ORDER)
    }
    logger.info(
        f"Classified {len(rankable)} candidates against the parent: "
        + ", ".join(f"{n} {name}" for name, n in counts.items())
        + f" (objective: {config.campaign_objective})"
    )
    if counts["improved"] == 0 and counts["neutral"] == 0:
        logger.warning(
            "Every candidate regressed against the parent. The best-ranked is "
            "the least bad, not an improvement."
        )

    if config.top_n is not None:
        keep = select_diverse(ordered, config.top_n)
        for candidate in ordered:
            if candidate not in keep:
                candidate.discarded_by = "Not in top N"
        logger.info(
            f"Kept {len(keep)} of {len(ordered)} by farthest-point selection, "
            f"so the shortlist is not N variants of one design."
        )

    return candidates
