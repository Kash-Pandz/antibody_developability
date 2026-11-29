import pytest

from structure_liabilities import AMBER_REGIONS, GREEN_REGIONS, assign_flag


@pytest.mark.parametrize(
    "metric,value,expected",
    [
        ("total_cdr_length", 36.9, "red"),
        ("total_cdr_length", 37.0, "amber"),
        ("total_cdr_length", 48.0, "green"),
        ("total_cdr_length", 65.0, "amber"),
        ("total_cdr_length", 65.1, "red"),
        ("psh", 95.76, "red"),
        ("psh", 95.77, "amber"),
        ("psh", 130.0, "green"),
        ("psh", 167.64, "amber"),
        ("psh", 211.65, "amber"),
        ("psh", 211.66, "red"),
        ("ppc", 1.0, "green"),
        ("ppc", 1.34, "amber"),
        ("ppc", 4.22, "amber"),
        ("ppc", 4.25, "red"),
        ("pnc", 1.99, "amber"),
        ("pnc", 5.00, "amber"),
        ("pnc", 5.68, "red"),
        ("sfvcsp", -30.61, "red"),
        ("sfvcsp", -30.60, "amber"),
        ("sfvcsp", 0.0, "green"),
    ],
)
def test_assign_flag(metric, value, expected):
    assert assign_flag(metric, value) == expected


def test_every_amber_region_is_reachable():
    # The shipped table once had red bounds that swallowed the amber bands whole.
    for metric, regions in AMBER_REGIONS.items():
        for minval, maxval in regions:
            assert assign_flag(metric, (minval + maxval) / 2) == "amber"


def test_every_green_region_is_reachable():
    for metric, regions in GREEN_REGIONS.items():
        for minval, maxval in regions:
            assert assign_flag(metric, (minval + maxval) / 2) == "green"


def test_amber_takes_precedence_at_a_shared_boundary():
    # Amber is checked first, so a value on a green/amber edge reads amber.
    assert assign_flag("psh", 111.40) == "amber"
    assert assign_flag("ppc", 1.34) == "amber"
