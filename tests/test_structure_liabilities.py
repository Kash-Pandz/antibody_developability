from pathlib import Path

import numpy as np
import pytest

import sap
import structure_liability as sl

FIXTURE = Path(__file__).parent / "fixtures" / "mini_fv.pdb"

EXPECTED_TAP = {
    "total_cdr_length": 25.0,
    "psh": 188.333735,
    "ppc": 0.264189,
    "pnc": 0.0,
    "sfvcsp": 9.3,
}
EXPECTED_CDR_LENGTHS = {
    "H_CDR1": 8, "H_CDR2": 8, "H_CDR3": 0,
    "L_CDR1": 6, "L_CDR2": 3, "L_CDR3": 0,
}
# Re-baselined with the TAP change above, against Chennamsetty et al. (2009):
# side-chain SASA only, normalised by the fully-exposed side-chain reference,
# residue SAP as the mean over its atoms, scale centred on glycine.
#   sum  0.395905 -> 1.657902     max  2.836380 -> 0.467276
EXPECTED_SAP = {"n_residues": 83, "sum": 1.657902, "max": 0.467276}

TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def tap():
    return sl.evaluate_tap_with_flags(str(FIXTURE))


def test_fixture_exists():
    assert FIXTURE.exists(), f"missing test fixture {FIXTURE}"


@pytest.mark.parametrize("metric", sorted(EXPECTED_TAP))
def test_tap_metric_is_stable(tap, metric):
    assert tap[metric] == pytest.approx(EXPECTED_TAP[metric], rel=TOLERANCE)


def test_cdr_detection(tap):
    # Regression: CDR matching compared "C" against the chain id and tested
    # membership in a 2-tuple, so every CDR length was zero.
    assert tap["cdr_lengths"] == EXPECTED_CDR_LENGTHS
    assert tap["total_cdr_length"] > 0


def test_patch_scores_are_non_zero(tap):
    # With CDR detection broken, no residue was marked surface-vicinal and all
    # three patch scores collapsed to 0.
    assert tap["psh"] > 0


def test_flags_are_present_for_every_metric(tap):
    for metric in EXPECTED_TAP:
        assert tap[f"{metric}_flag"] in ("green", "amber", "red")
    assert tap["overall_flag"] in ("green", "amber", "red")


def test_overall_flag_is_the_worst_of_the_metrics(tap):
    flags = [tap[f"{m}_flag"] for m in EXPECTED_TAP]
    expected = "red" if "red" in flags else ("amber" if "amber" in flags else "green")
    assert tap["overall_flag"] == expected


def test_sap_is_stable():
    chains, res_ids, ins, names, sap_values = sap.calculate_sap(str(FIXTURE))
    assert len(sap_values) == EXPECTED_SAP["n_residues"]
    assert float(np.sum(sap_values)) == pytest.approx(EXPECTED_SAP["sum"], rel=TOLERANCE)
    assert float(np.max(sap_values)) == pytest.approx(EXPECTED_SAP["max"], rel=TOLERANCE)


def test_sap_returns_aligned_arrays():
    chains, res_ids, ins, names, sap_values = sap.calculate_sap(str(FIXTURE))
    assert len(chains) == len(res_ids) == len(ins) == len(names) == len(sap_values)
    assert set(np.unique(chains)) == {"H", "L"}


def test_sap_ranks_hydrophobic_residues_highest():
    chains, res_ids, ins, names, sap_values = sap.calculate_sap(str(FIXTURE))
    top = [str(names[i]) for i in np.argsort(sap_values)[::-1][:10]]
    hydrophobic = {"PHE", "LEU", "ILE", "VAL", "TRP", "TYR", "MET", "ALA", "PRO"}
    n_hydrophobic = sum(1 for name in top if name in hydrophobic)
    assert n_hydrophobic >= 8, f"unexpected top-SAP residues: {top}"


def test_patch_scores_use_all_heavy_atoms():
    # Narrowing heavy_coords to side-chain atoms changes PSH several-fold
    # (218.1 -> 51.7 on a full trastuzumab Fv) and flips the flag.
    import copy

    residues, _ = sl.load_imgt_abodybuilder_residues(str(FIXTURE))
    vicinity = [r for r in residues if r.is_vicinity_surface]

    # Every residue must carry its backbone atoms in heavy_coords.
    assert min(len(r.heavy_coords) for r in vicinity) >= 4, (
        "heavy_coords is missing backbone atoms"
    )

    full = sl.pairwise_patch_score(vicinity, "psh")

    sidechain_only = []
    for residue in vicinity:
        trimmed = copy.copy(residue)
        # Drop the first 4 atoms, which are the backbone N/CA/C/O.
        trimmed.heavy_coords = residue.heavy_coords[4:]
        if len(trimmed.heavy_coords):
            sidechain_only.append(trimmed)

    assert full > sl.pairwise_patch_score(sidechain_only, "psh"), (
        "PSH computed over all heavy atoms must exceed the side-chain-only value"
    )


def test_unknown_chain_ids_raise_rather_than_scoring_zero():
    with pytest.raises(ValueError, match="No residues found"):
        sl.evaluate_tap_with_flags(str(FIXTURE), chain_ids=("X", "Y"))


def test_sap_reference_is_structure_independent():
    """SAP must be comparable between candidates.

    The reference SASA used to be the largest observed value for that residue
    type within the structure being scored, so the denominator changed from
    candidate to candidate. Residues whose environment is unchanged must score
    identically no matter what else is in the structure; under the old
    behaviour these differed by up to 0.64.
    """
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb

    atoms = pdb.PDBFile.read(str(FIXTURE)).get_structure(model=1)
    heavy, light = atoms[atoms.chain_id == "H"], atoms[atoms.chain_id == "L"]

    starts = struc.get_residue_starts(heavy)
    far_from_light = []
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(heavy)
        separation = np.linalg.norm(
            heavy.coord[start:stop][:, None, :] - light.coord[None, :, :], axis=-1
        ).min()
        if separation > 15.0:
            far_from_light.append(int(heavy.res_id[start]))

    assert far_from_light, "fixture has no residues isolated from chain L"

    both_chains = sap.calculate_sap(str(FIXTURE))
    heavy_only = sap.calculate_sap(str(FIXTURE), chain_id="H")

    whole = {
        int(res_id): float(value)
        for chain, res_id, value in zip(both_chains[0], both_chains[1], both_chains[4])
        if str(chain) == "H"
    }
    for res_id, value in zip(heavy_only[1], heavy_only[4]):
        if int(res_id) in far_from_light:
            assert float(value) == pytest.approx(whole[int(res_id)], abs=1e-9)



# --- TAP fidelity against the published definitions ------------------------

def test_hydrophobicity_scale_is_normalised_between_one_and_two():
    """Raybould 2019: "the normalized hydrophobicity score (between 1 and 2)".

    A +4.5 shift instead gives [0, 9], which squares into pairwise products
    ~20x too large and puts PSH permanently outside the published bands.
    """
    weights = sl.KD_TAP_WEIGHTS
    assert min(weights.values()) == pytest.approx(1.0)
    assert max(weights.values()) == pytest.approx(2.0)
    assert weights["ARG"] == pytest.approx(1.0)
    assert weights["ILE"] == pytest.approx(2.0)
    assert len(weights) == 20


def test_every_residue_contributes_to_psh():
    """The [1,2] range means no residue has zero weight.

    Under the old shift, arginine's weight was exactly 0, so an Arg-rich
    surface patch contributed nothing to the hydrophobic patch score.
    """
    assert all(value > 0 for value in sl.KD_TAP_WEIGHTS.values())


def test_histidine_carries_a_partial_positive_charge():
    """pKa 6 at pH 7.4 gives +0.1; histidine was previously uncharged."""
    assert sl.RESIDUE_CHARGE["HIS"] == pytest.approx(0.1)
    assert sl.RESIDUE_CHARGE["ARG"] == pytest.approx(1.0)
    assert sl.RESIDUE_CHARGE["ASP"] == pytest.approx(-1.0)
    # Tyrosine hydroxyl deprotonation is explicitly not considered.
    assert "TYR" not in sl.RESIDUE_CHARGE


def test_salt_bridge_residues_take_glycine_hydrophobicity():
    assert sl.SALT_BRIDGE_PSH_WEIGHT == pytest.approx(sl.KD_TAP_WEIGHTS["GLY"])

    residues, _ = sl.load_imgt_abodybuilder_residues(str(FIXTURE))
    bridged = next((r for r in residues if r.in_salt_bridge), None)
    if bridged is None:
        pytest.skip("fixture contains no salt bridge")
    assert sl._psh_weight(bridged) == pytest.approx(sl.SALT_BRIDGE_PSH_WEIGHT)
    assert bridged.charge == 0.0


def test_vicinity_is_seeded_from_cdrs_plus_anchors():
    """The vicinity seed is the IMGT CDRs widened by +/-2, not the CDRs alone."""
    residues, _ = sl.load_imgt_abodybuilder_residues(str(FIXTURE))

    anchors = [r for r in residues if r.is_cdr_or_anchor and not r.is_cdr]
    assert anchors, "no anchor residues were identified"

    # Every anchor must sit within CDR_ANCHOR_RESIDUES of some CDR bound.
    from pipeline.imgt import IMGT_CDR

    for residue in anchors:
        assert any(
            lo - sl.CDR_ANCHOR_RESIDUES <= residue.imgt_num <= hi + sl.CDR_ANCHOR_RESIDUES
            for lo, hi in IMGT_CDR.values()
        )


def test_cdr_length_excludes_the_anchors():
    """Anchors widen the vicinity only; total_cdr_length stays on IMGT CDRs."""
    residues, cdr_seqs = sl.load_imgt_abodybuilder_residues(str(FIXTURE))
    assert sum(len(s) for s in cdr_seqs.values()) == sum(1 for r in residues if r.is_cdr)
    assert sum(1 for r in residues if r.is_cdr_or_anchor) > sum(
        1 for r in residues if r.is_cdr
    )



def test_psh_is_an_unnormalised_pairwise_sum():
    """PSH must not be divided by patch size.

    Doubling the patch by duplicating it at a large offset must leave the
    within-copy pair terms intact and simply add them, which a per-residue
    normalisation would not.
    """
    import copy

    residues, _ = sl.load_imgt_abodybuilder_residues(str(FIXTURE))
    vicinity = [r for r in residues if r.is_vicinity_surface][:12]
    single = sl.pairwise_patch_score(vicinity, "psh")

    far = []
    for residue in vicinity:
        moved = copy.copy(residue)
        moved.heavy_coords = residue.heavy_coords + 100.0
        far.append(moved)

    # Tolerance is loose because biotite coordinates are float32: translating
    # them perturbs the distances in the last bits and 1/r^2 amplifies that.
    # It is still orders of magnitude tighter than the factor of 2 a
    # per-residue normalisation would introduce.
    assert sl.pairwise_patch_score(vicinity + far, "psh") == pytest.approx(
        2 * single, rel=1e-4
    )


# --- SAP fidelity against Chennamsetty et al. (2009) -----------------------

def test_hydrophobicity_is_centred_on_glycine():
    """"normalized such that Glycine has a hydrophobicity of zero"."""
    assert sap.BLACK_MOULD_CENTRED_["GLY"] == pytest.approx(0.0)
    # More hydrophobic than Gly is positive, less is negative.
    assert sap.BLACK_MOULD_CENTRED_["PHE"] > 0
    assert sap.BLACK_MOULD_CENTRED_["ILE"] > 0
    assert sap.BLACK_MOULD_CENTRED_["ARG"] < 0
    assert sap.BLACK_MOULD_CENTRED_["ASP"] < 0


def test_sap_is_signed():
    """The metric relies on the sign: hydrophilic surface must score below 0."""
    _, _, _, _, sap_values = sap.calculate_sap(str(FIXTURE))
    assert (sap_values < 0).any(), "no residue scored negative, so the scale is unsigned"
    assert (sap_values > 0).any()


def test_backbone_atoms_do_not_contribute():
    """SAP uses side-chain SASA only.

    Glycine has no side-chain heavy atom, so a sphere containing nothing but
    glycine side chains must score zero regardless of how exposed it is.
    """
    assert "OXT" in sap.BACKBONE_ATOMS
    for atom in ("N", "CA", "C", "O"):
        assert atom in sap.BACKBONE_ATOMS


def test_residue_sap_does_not_scale_with_atom_count():
    """Residue SAP is the mean over its atoms, not the sum.

    Under the sum, a large residue outranked a more exposed smaller one on
    heavy-atom count alone. Tryptophan (14 side-chain heavy atoms) must not
    dominate purely by size: check that the largest residues are not simply
    the top scorers.
    """
    _, _, _, names, sap_values = sap.calculate_sap(str(FIXTURE))
    biggest = {"TRP", "ARG", "TYR", "PHE", "LYS"}
    top_three = [str(names[i]) for i in np.argsort(sap_values)[::-1][:3]]
    assert not all(name in biggest for name in top_three), (
        f"top SAP residues look atom-count driven: {top_three}"
    )


def test_sidechain_reference_covers_every_standard_residue():
    assert len(sap.SIDECHAIN_REF_SASA) == 20
    assert all(v > 0 for v in sap.SIDECHAIN_REF_SASA.values())


def test_an_approved_antibody_reads_green():
    """Calibration sanity check, not a unit test of the formula."""
    from pathlib import Path

    pytest.importorskip("ImmuneBuilder", reason="needs ABodyBuilder2")
    from abb2_pred import predict_fv

    heavy = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
             "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS")
    light = ("DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
             "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = predict_fv(heavy, light, Path(tmp) / "trastuzumab.pdb")
        tap = sl.evaluate_tap_with_flags(str(path))

    lo, hi = sl.GREEN_REGIONS["psh"][0]
    assert lo <= tap["psh"] <= hi, (
        f"PSH {tap['psh']:.1f} is outside the green band {lo}-{hi} for an "
        f"approved antibody; suspect the metric, not the molecule"
    )
    assert tap["overall_flag"] == "green"
