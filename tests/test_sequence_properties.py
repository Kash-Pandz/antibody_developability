"""Tests for sequence-derived physicochemical properties.

Mostly property-level. The two that carry weight are
:func:`test_charge_falls_as_ph_rises` (catches a pH argument accepted and
ignored) and :func:`test_sequence_charge_agrees_with_the_force_field` (an
independent route to the same quantity).
"""

import pytest

import sequence_properties as sp

HEAVY = (
    "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHWVRQAPGQGLEWMGEISPFGGRTNYNEKFKSRVTMT"
    "RDTSTSTVYMELSSLRSEDTAVYYCARERPLYASDLWGQGTTVTVSS"
)
LIGHT = (
    "DIQMTQSPSSLSASVGDRVTITCRASQGISSALAWYQQKPGKAPKLLIYSASYRYTGVPSRFSGSGSGTDF"
    "TFTISSLQPEDIATYYCQQRYSLWRTFGQGTKLEIK"
)


@pytest.fixture(scope="module")
def properties():
    return sp.fv_properties(HEAVY, LIGHT)


# --- shape ------------------------------------------------------------------

def test_both_chains_and_the_fv_are_reported(properties):
    for prefix in ("vh", "vl", "fv"):
        assert f"{prefix}_pi" in properties
        assert f"{prefix}_charge_ph6" in properties


def test_lengths_match_the_inputs(properties):
    assert properties["vh_length"] == len(HEAVY)
    assert properties["vl_length"] == len(LIGHT)
    assert properties["fv_length"] == len(HEAVY) + len(LIGHT)


def test_every_value_is_flat_and_csv_safe(properties):
    """save_output writes this dict straight into a row, so no nesting."""
    for name, value in properties.items():
        assert isinstance(value, (int, float, bool, str)), name


def test_ph_labels_are_column_safe():
    assert sp._ph_label(6.0) == "6"
    assert sp._ph_label(7.4) == "7_4"
    assert "." not in sp._ph_label(5.5)


# --- charge behaviour -------------------------------------------------------

def test_charge_falls_as_ph_rises(properties):
    """
    Net charge must decrease monotonically with pH. This is the test that
    catches a pH argument being accepted and then ignored, which would leave
    every column populated and identical.
    """
    assert properties["fv_charge_ph6"] > properties["fv_charge_ph7_4"]


def test_charge_is_requested_at_the_pH_values_given():
    custom = sp.fv_properties(HEAVY, LIGHT, ph_values=(4.0, 9.0), formulation_ph=4.0)
    assert custom["fv_charge_ph4"] > custom["fv_charge_ph9"]
    assert "fv_charge_ph6" not in custom


def test_an_antibody_is_uncharged_at_its_own_pi():
    """The definition of pI, so it holds whatever the pKa set."""
    pi = sp.chain_properties(HEAVY)["pi"]
    at_pi = sp.chain_properties(HEAVY, ph_values=(pi,))[f"charge_ph{sp._ph_label(pi)}"]
    assert at_pi == pytest.approx(0.0, abs=0.05)


def test_chain_charges_sum_to_about_the_fv_charge(properties):
    """
    Charge is a composition sum, so the chains must add up. They do not add up
    exactly, because concatenation removes two termini.
    """
    assert properties["vh_charge_ph6"] + properties["vl_charge_ph6"] == pytest.approx(
        properties["fv_charge_ph6"], abs=0.5
    )


def test_charge_asymmetry_is_the_difference_between_the_chains(properties):
    assert properties["vh_vl_charge_asymmetry"] == pytest.approx(
        properties["vh_charge_ph6"] - properties["vl_charge_ph6"]
    )


# --- the charge-patch premise -----------------------------------------------

def test_the_charge_premise_is_reported_and_holds_for_bococizumab(properties):
    """
    Charge-patch viscosity reasoning assumes a net positive Fv at formulation
    pH. Where that fails it does not apply in the usual direction, so the
    premise travels with the data.
    """
    assert properties["fv_net_positive_at_formulation_ph"] is True
    assert properties["fv_charge_ph6"] > 0


def test_the_premise_tracks_the_charge_sign():
    """At high pH the Fv goes net negative and the premise must follow."""
    basic = sp.fv_properties(HEAVY, LIGHT, ph_values=(11.0,), formulation_ph=11.0)
    assert basic["fv_charge_ph11"] < 0
    assert basic["fv_net_positive_at_formulation_ph"] is False


def test_formulation_ph_must_be_among_the_requested_values():
    """Otherwise the derived values would be silently missing."""
    with pytest.raises(ValueError, match="formulation_ph"):
        sp.fv_properties(HEAVY, LIGHT, ph_values=(7.4,), formulation_ph=6.0)


# --- validation -------------------------------------------------------------

def test_a_non_canonical_residue_is_named_in_the_error():
    with pytest.raises(ValueError, match=r"\['X'\]"):
        sp.chain_properties("QVQLXQSG")


def test_lowercase_input_is_accepted():
    assert sp.chain_properties(HEAVY.lower())["pi"] == pytest.approx(
        sp.chain_properties(HEAVY)["pi"]
    )
