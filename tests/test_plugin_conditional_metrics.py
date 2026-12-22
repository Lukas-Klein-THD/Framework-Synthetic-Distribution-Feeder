"""Tests for the metric set lTV, KL, TV and leakage (plugins/conditional/metrics.py)."""

import numpy as np
import pytest

from gridgen import Feeder
from plugins.conditional.config import LADDER, ContextConfig, QCBMConfig, TableConfig
from plugins.conditional.encoding import ContextEncoder, OutcomeVocabulary
from plugins.conditional.metrics import (METRICS, ContextReference, conditional_entropy,
                                         kl_divergence, leakage_total_variation,
                                         outcome_scores, total_variation)
from plugins.conditional.models.qcbm import QCBMModel
from plugins.conditional.models.table import BackoffTable

TARGET = np.array([0.5, 0.3, 0.2])
MODEL = np.array([0.4, 0.4, 0.2])


# ── one distribution ─────────────────────────────────────────────────────────
def test_total_variation_matches_the_hand_computation():
    assert total_variation([0.5, 0.5], [0.25, 0.75]) == pytest.approx(0.25)


def test_every_metric_is_zero_for_the_target_itself():
    assert outcome_scores(TARGET, 0.0, TARGET) == pytest.approx(dict.fromkeys(METRICS, 0.0))


def test_leakage_is_charged_even_when_the_shape_is_exact():
    scores = outcome_scores(TARGET, 0.25, TARGET)
    assert scores["tv"] == pytest.approx(0.0)               # renormalised, nothing to see
    assert scores["ltv"] == pytest.approx(0.25)
    assert scores["kl"] == pytest.approx(-np.log2(0.75))


def test_one_leakage_bin_equals_the_sum_over_all_measurement_results():
    """However the leaked probability is spread over the invalid bitstrings."""
    leakage = 0.3
    everything = np.concatenate([MODEL * (1 - leakage), leakage * np.array([0.7, 0.2, 0.1])])
    target = np.concatenate([TARGET, np.zeros(3)])
    assert leakage_total_variation(MODEL, leakage, TARGET) == \
        pytest.approx(total_variation(everything, target))
    assert kl_divergence(TARGET, MODEL, leakage) == \
        pytest.approx(kl_divergence(target, everything))


def test_leakage_and_tv_bound_ltv():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, q, leakage = rng.dirichlet(np.ones(28)), rng.dirichlet(np.ones(28)), rng.random()
        s = outcome_scores(p, leakage, q)
        assert leakage - 1e-12 <= s["ltv"] <= leakage + (1 - leakage) * s["tv"] + 1e-12


def test_kl_puts_the_data_first_and_is_in_bits():
    assert kl_divergence([1.0, 0.0], [0.5, 0.5]) == pytest.approx(1.0)
    assert np.isfinite(kl_divergence([0.5, 0.5], [1.0, 0.0]))    # an exact 0 is guarded


def test_kl_sees_a_lost_outcome_that_tv_barely_notices():
    target = np.array([0.99, 0.01])
    lost, blurred = np.array([1 - 1e-60, 1e-60]), np.array([0.98, 0.02])
    assert total_variation(lost, target) == pytest.approx(total_variation(blurred, target))
    assert kl_divergence(target, lost) > 100 * kl_divergence(target, blurred)


def test_conditional_entropy_matches_the_hand_computation():
    # context 0: a fair coin over two rows (1 bit); context 1: certain over two rows (0)
    assert conditional_entropy([0, 0, 1, 1], [0, 1, 2, 2]) == pytest.approx(0.5)


# ── one distribution per context ─────────────────────────────────────────────
def _feeders(n=30, m=12):
    """Random trees whose children mostly repeat the parent's values."""
    out = []
    for seed in range(n):
        rng = np.random.default_rng(seed)
        adjacency = np.zeros((m, m), dtype=np.float32)
        ampacity, phase = np.full(m, 400.0), np.full(m, 6.0)
        for j in range(1, m):
            parent = rng.integers(max(0, j - 3), j)
            adjacency[parent, j] = 1.0
            ampacity[j], phase[j] = ampacity[parent], phase[parent]
            if rng.random() < 0.3:
                ampacity[j], phase[j] = 160.0, float(rng.integers(3))
        out.append(Feeder(adjacency, {"length": np.full(m, 0.05, dtype=np.float32),
                                      "ampacity": ampacity.astype(np.float32),
                                      "phase": phase.astype(np.float32)}))
    return out


@pytest.fixture(scope="module")
def ladder():
    """Every rung fitted on the same feeders, and the reference on R5's context."""
    feeders = _feeders()
    voc = OutcomeVocabulary().fit(feeders)
    models = {}
    for rung, (context, table) in LADDER.items():
        encoder = ContextEncoder(voc, context)
        fields, targets = encoder.encode_feeders(feeders, np.random.default_rng(0))
        models[rung] = BackoffTable(encoder, table).fit(fields, targets)
    return feeders, models, ContextReference(models["R5"].encoder, feeders)


def test_kl_on_a_fixed_context_is_the_likelihood_minus_one_constant(ladder):
    feeders, models, reference = ladder
    for model in models.values():
        fields, targets = model.encoder.encode_feeders(feeders, np.random.default_rng(0))
        bits = float(model.bits(fields, targets).mean())
        assert reference.score(model)["kl"] == pytest.approx(bits - reference.entropy)


def test_a_fixed_context_ranks_the_uninformed_model_last(ladder):
    _, models, reference = ladder
    scores = {rung: reference.score(models[rung]) for rung in ("R1", "R2", "R5")}
    for metric in ("ltv", "kl", "tv"):
        assert scores["R1"][metric] > scores["R2"][metric] > scores["R5"][metric]


def test_only_a_factorised_table_leaks(ladder):
    """It can draw a pair that no feeder has; a joint one cannot."""
    feeders, models, reference = ladder
    encoder = models["R2"].encoder
    factorised = BackoffTable(encoder, TableConfig(factorised=True)).fit(
        *encoder.encode_feeders(feeders, np.random.default_rng(0)))
    assert reference.score(models["R2"])["leakage"] == pytest.approx(0.0, abs=1e-9)
    assert reference.score(factorised)["leakage"] > 0.001


def test_the_reference_refuses_a_model_that_reads_more_than_it_holds(ladder):
    feeders, models, _ = ladder
    narrow = ContextReference(models["R2"].encoder, feeders)
    with pytest.raises(ValueError, match="richer context"):
        narrow.score(models["R5"])


def test_the_floor_is_above_zero_and_below_a_wrong_model(ladder):
    _, models, reference = ladder
    floor = reference.floor(models["R5"], np.random.default_rng(0))
    assert 0 < floor["kl"] < reference.score(models["R1"])["kl"]
    assert 0 < floor["tv"] < reference.score(models["R1"])["tv"]


def test_a_circuit_answers_with_its_leaked_probability_missing(ladder):
    _, models, reference = ladder
    circuit = QCBMModel(ContextEncoder(models["R2"].vocabulary, ContextConfig(
        use_subtree=False, use_sibling_subtree=False, use_previous_sibling=False)),
        QCBMConfig(n_layers=1))
    circuit._set_values(np.random.default_rng(0).uniform(0, 2 * np.pi, len(circuit.theta)))
    assert circuit.leakage > 0
    raw = circuit.raw_probs({"parent": np.zeros(3, dtype=int)})
    np.testing.assert_allclose(raw.sum(1), 1 - circuit.leakage)
    assert reference.score(circuit)["leakage"] == pytest.approx(circuit.leakage)
