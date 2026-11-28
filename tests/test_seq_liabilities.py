"""Sequence liability scanning and IMGT region classification."""

import pytest

from pipeline.imgt import chain_class
from sequence_liability import classify_region, scan_domain, scan_domains


def make_domain(seq: str, chain: str = "H", start: int = 1, domain_id: str = "t"):
    """Build a numbered domain with consecutive IMGT positions from `start`."""
    return {
        "id": domain_id,
        "chain": chain,
        "domain_idx": 0,
        "positions": [
            {"aa": aa, "imgt": start + i, "ins": ""} for i, aa in enumerate(seq)
        ],
    }


def make_domain_at(pairs, chain: str = "H", domain_id: str = "t"):
    """Build a domain from explicit (imgt_position, residue) pairs."""
    return {
        "id": domain_id,
        "chain": chain,
        "domain_idx": 0,
        "positions": [{"aa": aa, "imgt": pos, "ins": ""} for pos, aa in pairs],
    }


# --- region classification -------------------------------------------------

@pytest.mark.parametrize(
    "pos,expected",
    [
        (26, "framework"), (27, "CDR1"), (38, "CDR1"), (39, "framework"),
        (55, "framework"), (56, "CDR2"), (65, "CDR2"), (66, "framework"),
        (104, "framework"), (105, "CDR3"), (117, "CDR3"), (118, "vernier"),
    ],
)
def test_cdr_boundaries(pos, expected):
    assert classify_region(pos, "H") == expected


def test_vernier_positions_are_chain_specific():
    # 87 is a heavy-chain vernier position, not a light-chain one.
    assert classify_region(87, "H") == "vernier"
    assert classify_region(87, "L") == "framework"
    # 4 is a light-chain vernier position, not a heavy-chain one.
    assert classify_region(4, "L") == "vernier"
    assert classify_region(4, "H") == "framework"


def test_kappa_is_treated_as_light():
    """ANARCI reports kappa chains as 'K'; they must classify as light."""
    assert classify_region(4, "K") == "vernier"
    assert chain_class("K") == "light"
    assert chain_class("lambda") == "light"
    assert chain_class(None) == ""


def test_unknown_chain_falls_back_to_framework():
    assert classify_region(87, "X") == "framework"


# --- motif scanning --------------------------------------------------------

def test_each_motif_class_is_detected():
    # NG deamidation, DG isomerisation, DP fragmentation, M oxidation,
    # NVT glycosylation sequon, plus the two cysteines a domain should have.
    domain = make_domain("CNGDGDPMNVTC")
    kinds = {hit["kind"] for hit in scan_domain(domain)}
    assert kinds == {
        "deamidation", "isomerisation", "fragmentation", "oxidation", "glycosylation"
    }


def test_glycosylation_sequon_rejects_proline():
    """N-x-S/T is not a sequon when x is proline."""
    assert not [h for h in scan_domain(make_domain("CNPTC")) if h["kind"] == "glycosylation"]
    assert [h for h in scan_domain(make_domain("CNVTC")) if h["kind"] == "glycosylation"]


def test_motif_is_reported_at_its_first_residue():
    # NG placed so the N sits at IMGT 30, inside CDR1.
    domain = make_domain_at([(29, "C"), (30, "N"), (31, "G"), (32, "C")])
    hit = next(h for h in scan_domain(domain) if h["motif"] == "NG")
    assert hit["imgt"] == 30
    assert hit["region"] == "CDR1"
    assert hit["residue"] == "N"


def test_two_cysteines_is_not_a_liability():
    assert not [h for h in scan_domain(make_domain("CAAAC")) if h["kind"] == "unpaired_Cys"]


@pytest.mark.parametrize("n_cys,seq", [(0, "AAAA"), (1, "CAAA"), (3, "CACAC")])
def test_wrong_cysteine_count_is_flagged(n_cys, seq):
    hits = [h for h in scan_domain(make_domain(seq)) if h["kind"] == "unpaired_Cys"]
    assert len(hits) == 1
    assert hits[0]["motif"] == f"{n_cys} Cys"


def test_vernier_flag_is_set():
    # M at IMGT 87, a heavy-chain vernier position.
    domain = make_domain_at([(86, "C"), (87, "M"), (88, "C")])
    hit = next(h for h in scan_domain(domain) if h["motif"] == "M")
    assert hit["region"] == "vernier"
    assert hit["is_vernier"] is True


# --- aggregation ---------------------------------------------------------

def test_scan_domains_concatenates_across_chains():
    heavy = make_domain("CNGC", chain="H")
    light = make_domain("CDGC", chain="K")
    hits = scan_domains([heavy, light])
    assert {h["chain"] for h in hits} == {"H", "K"}




# --- motif coverage added after review -------------------------------------

def test_tryptophan_oxidation_is_detected():
    """Trp oxidation was missing from the motif set entirely."""
    hits = [h for h in scan_domain(make_domain("CAAWAAC")) if h["motif"] == "W"]
    assert len(hits) == 1
    assert hits[0]["kind"] == "oxidation"


@pytest.mark.parametrize(
    "motif,seq,kind",
    [
        ("NT", "CNTC", "deamidation"),
        ("NN", "CNNC", "deamidation"),
        ("DT", "CDTC", "isomerisation"),
        ("DD", "CDDC", "isomerisation"),
        ("DH", "CDHC", "isomerisation"),
    ],
)
def test_motifs_added_after_review_are_detected(motif, seq, kind):
    hits = [h for h in scan_domain(make_domain(seq)) if h["motif"] == motif]
    assert len(hits) == 1
    assert hits[0]["kind"] == kind


def test_overlapping_motifs_are_all_reported():
    """finditer consumes its match, so plain patterns missed overlaps.

    "DDD" carries two overlapping DD motifs and "NNST" two sequons (NNS and
    NST); both used to report only the first.
    """
    dd = [h for h in scan_domain(make_domain("CDDDC")) if h["motif"] == "DD"]
    assert [h["imgt"] for h in dd] == [2, 3]

    sequons = [
        h for h in scan_domain(make_domain("CNNSTC")) if h["kind"] == "glycosylation"
    ]
    assert [h["imgt"] for h in sequons] == [2, 3]


def test_motifs_carry_a_risk_annotation():
    hits = scan_domain(make_domain("CNGNTC"))
    risk = {h["motif"]: h["risk"] for h in hits}
    assert risk["NG"] == "high"
    assert risk["NT"] == "moderate"


# --- cysteine accounting ---------------------------------------------------

def test_an_even_count_above_two_is_not_called_unpaired():
    """Four cysteines is most likely a second, engineered disulfide.

    The old "count != 2" test flagged it as unpaired_Cys, which is a
    disqualifying liability by default, so a deliberate extra disulfide was
    discarded as a defect.
    """
    hits = scan_domain(make_domain("CAACCAAC"))
    assert not [h for h in hits if h["kind"] == "unpaired_Cys"]
    extra = [h for h in hits if h["kind"] == "extra_Cys_pair"]
    assert len(extra) == 1
    assert extra[0]["motif"] == "4 Cys"


def test_an_odd_count_is_still_unpaired():
    hits = [h for h in scan_domain(make_domain("CAACCACC")) if h["kind"] == "unpaired_Cys"]
    assert len(hits) == 1


def test_extra_cys_pair_is_not_disqualifying_by_default():
    from pipeline.utils.data_classes import RunConfig

    assert "extra_Cys_pair" not in RunConfig.__dataclass_fields__[
        "dq_sequence_liabilities"
    ].default_factory()
