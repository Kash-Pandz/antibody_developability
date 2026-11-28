"""
Chemical liability motifs on IMGT-numbered V domains.
"""

import re

from pipeline.imgt import IMGT_CDR, IMGT_VERNIER, chain_class

# Liability motifs, as (kind, label, pattern, risk). 
MOTIFS = [
    # Asn deamidation. NG is the dominant hotspot; the rest are slower.
    ("deamidation",   "NG",    re.compile(r"(?=NG)"), "high"),
    ("deamidation",   "NS",    re.compile(r"(?=NS)"), "moderate"),
    ("deamidation",   "NT",    re.compile(r"(?=NT)"), "moderate"),
    ("deamidation",   "NN",    re.compile(r"(?=NN)"), "moderate"),
    # Asp isomerisation via the succinimide intermediate.
    ("isomerisation", "DG",    re.compile(r"(?=DG)"), "high"),
    ("isomerisation", "DS",    re.compile(r"(?=DS)"), "moderate"),
    ("isomerisation", "DT",    re.compile(r"(?=DT)"), "moderate"),
    ("isomerisation", "DD",    re.compile(r"(?=DD)"), "moderate"),
    ("isomerisation", "DH",    re.compile(r"(?=DH)"), "moderate"),
    # Acid-catalysed backbone cleavage.
    ("fragmentation", "DP",    re.compile(r"(?=DP)"), "high"),
    # Oxidation. Trp was previously missing entirely, and is often the more
    # consequential site of the two: oxidation to kynurenine is irreversible
    # and a CDR Trp is frequently a contact residue.
    ("oxidation",     "M",     re.compile(r"(?=M)"),  "moderate"),
    ("oxidation",     "W",     re.compile(r"(?=W)"),  "moderate"),
    ("glycosylation", "NxS/T", re.compile(r"(?=N[^P][ST])"), "high"),
]


def classify_region(imgt_pos, chain_id, cdr_ranges=IMGT_CDR, vernier_map=IMGT_VERNIER):
    """Classify CDR and Vernier regions on sequence."""

    for name, (lb, hb) in cdr_ranges.items():
        if lb <= imgt_pos <= hb:
            return name

    vernier_pos = vernier_map.get(chain_class(chain_id), set())
    return "vernier" if imgt_pos in vernier_pos else "framework"


def scan_domain(
    domain,
    cdr_ranges=IMGT_CDR,
    vernier_map=IMGT_VERNIER,
):
    """Scan a numbered domain dict from `number_fasta` for liability motifs."""
    positions = domain["positions"]
    seq = "".join(p["aa"].upper() for p in positions)
    chain_ = domain.get("chain") or domain.get("chain_type")

    hits = []
    for kind, label, pattern, risk in MOTIFS:
        for match in pattern.finditer(seq):
            idx = match.start()
            pos_info = positions[idx]
            imgt_pos = pos_info["imgt"]
            region = classify_region(imgt_pos, chain_, cdr_ranges, vernier_map)
            hits.append({
                "id": domain["id"],
                "chain": domain.get("chain"),
                "domain_idx": domain.get("domain_idx", 0),
                "kind": kind,
                "motif": label,
                "risk": risk,
                "imgt": imgt_pos,
                "ins": pos_info.get("ins", ""),
                "residue": seq[idx],
                "region": region,
                "is_vernier": region == "vernier",
            })

    n_cys = seq.count("C")
    if n_cys < 2 or n_cys % 2 != 0:
        cys_kind, cys_risk = "unpaired_Cys", "high"
    elif n_cys > 2:
        cys_kind, cys_risk = "extra_Cys_pair", "moderate"
    else:
        cys_kind = None

    if cys_kind is not None:
        hits.append({
            "id": domain["id"],
            "chain": domain.get("chain"),
            "domain_idx": domain.get("domain_idx", 0),
            "kind": cys_kind,
            "motif": f"{n_cys} Cys",
            "risk": cys_risk,
            "imgt": -1,
            "ins": "",
            "residue": "C",
            "region": "-",
            "is_vernier": False,
        })

    return hits


def scan_domains(
    domains,
    cdr_ranges=IMGT_CDR,
    vernier_map=IMGT_VERNIER,
):
    """Scan a list or iterable of numbered domains and return liability hit dicts."""
    all_hits = []
    for dom in domains:
        all_hits.extend(scan_domain(dom, cdr_ranges=cdr_ranges, vernier_map=vernier_map))
    return all_hits
