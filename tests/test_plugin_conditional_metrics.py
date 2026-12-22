import numpy as np
import pytest

from plugins.conditional.metrics import (as_reference, jensen_shannon, total_variation,
                                         with_leakage)


def test_jensen_shannon_is_zero_only_for_the_same_distribution():
    p = np.array([0.5, 0.3, 0.2])
    assert jensen_shannon(p, p) == pytest.approx(0.0, abs=1e-12)
    assert jensen_shannon(p, np.array([0.4, 0.3, 0.3])) > 0


def test_jensen_shannon_saturates_at_one_bit_for_disjoint_support():
    """What KL cannot do: a model that gives an observed outcome 0 is bounded, not
    infinite, which is the whole reason this sits beside the log-likelihood."""
    assert jensen_shannon([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert np.isfinite(jensen_shannon([1e-300, 1 - 1e-300], [1.0, 0.0]))


def test_jensen_shannon_is_symmetric():
    p, q = [0.7, 0.2, 0.1], [0.1, 0.1, 0.8]
    assert jensen_shannon(p, q) == pytest.approx(jensen_shannon(q, p))


def test_leakage_becomes_a_bin_that_the_reference_leaves_empty():
    p = with_leakage([0.5, 0.5], 0.2)
    assert p.sum() == pytest.approx(1.0)
    assert p[-1] == pytest.approx(0.2)
    assert as_reference([0.5, 0.5])[-1] == 0.0


def test_leakage_is_charged_for_even_when_the_shape_is_exact():
    """The point of the extra bin: renormalised, these two agree perfectly."""
    q = [0.5, 0.5]
    assert jensen_shannon(q, q) == pytest.approx(0.0, abs=1e-12)
    assert jensen_shannon(with_leakage(q, 0.3), as_reference(q)) > 0.1


def test_total_variation_matches_the_hand_computation():
    assert total_variation([0.5, 0.5], [0.25, 0.75]) == pytest.approx(0.25)
