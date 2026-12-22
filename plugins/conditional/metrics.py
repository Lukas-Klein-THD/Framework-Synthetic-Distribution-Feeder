"""Distributional distances between a model's outcome distribution and a reference.

Held-out negative log-likelihood (``models.base.bits``) is the notebook's headline
number and these are its companions: it scores the outcomes the test nodes actually
took, weighting each by how often it occurs, and so says little about the rare pairs
and nothing at all about leakage.  These two compare whole distributions instead.
"""
import numpy as np


def total_variation(p, q) -> float:
    """Half the L1 distance: the largest disagreement on any single event, in [0, 1]."""
    return float(0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def jensen_shannon(p, q) -> float:
    """Jensen-Shannon divergence in bits: 0 when equal, 1 when disjoint.

    Symmetric and finite wherever either side is 0, which is what KL is not: a circuit
    that puts 1e-64 on an outcome the test set contains makes a cross entropy that is
    dominated by that one node, while the JSD simply saturates.  Both arguments are
    taken as given; neither is renormalised, so a caller that wants leakage counted
    passes it in as an extra bin (see ``with_leakage``).
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = 0.5 * (p + q)

    def kl(a):
        nonzero = a > 0                      # 0 log 0 is 0, and m >= a/2 > 0 there
        return float(np.sum(a[nonzero] * np.log2(a[nonzero] / m[nonzero])))

    return 0.5 * kl(p) + 0.5 * kl(q)


def with_leakage(p, leakage: float) -> np.ndarray:
    """A model's outcome probabilities as a distribution over outcomes *and* failure.

    ``QCBMModel.outcome_probs`` renormalises, so leakage -- mass the circuit puts on
    measurement results that stand for no outcome -- is invisible to every score taken
    on it.  Appending it as one more bin puts it back: compare against a reference with
    a 0 in that bin and a circuit is charged for the mass it threw away.
    """
    return np.append(np.asarray(p, dtype=float) * (1.0 - leakage), leakage)


def as_reference(q) -> np.ndarray:
    """A reference distribution extended with the 0 bin ``with_leakage`` adds.

    Real data never leaks, so the bin is 0 and the only thing that can occupy it is a
    circuit's own lost amplitude.
    """
    return np.append(np.asarray(q, dtype=float), 0.0)
