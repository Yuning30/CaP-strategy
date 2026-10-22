import pytest

from capstrat.analysis import compute_gaps


def test_gap_arithmetic():
    g = compute_gaps(0.5, 0.125)
    assert g.expl_init == 0.5 and g.expl_tuned == 0.125
    assert g.parameter_gap == pytest.approx(0.375)
    assert g.structure_gap == 0.125
    assert g.parameter_gap_frac == pytest.approx(0.75)


def test_gap_zero_init():
    g = compute_gaps(0.0, 0.0)
    assert g.parameter_gap == 0.0 and g.parameter_gap_frac == 0.0


def test_equal_within_tolerance_ok():
    compute_gaps(0.3, 0.3 + 1e-13)


def test_tuned_worse_than_init_raises():
    with pytest.raises(ValueError):
        compute_gaps(0.3, 0.31)
