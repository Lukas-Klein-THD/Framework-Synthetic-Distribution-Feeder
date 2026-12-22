"""Tests for the quantum building blocks of the conditional plugin."""

import os

import numpy as np
import pytest

from plugins.distribution.config import CHECKPOINT_ROOT

from plugins.conditional.encoding import OutcomeVocabulary
from plugins.conditional.quantum.ansatz import ROTATIONS
from plugins.conditional.quantum.basis import CONDUCTOR_BITS, ENCODINGS, BasisMap
from plugins.conditional.quantum.registers import Layout, Register

#: the vocabulary of the held-out checkpoints: 17 ampacity classes, 28 pairs
AMPACITY_CLASSES = [151, 165, 170, 205, 295, 325, 350, 370, 390, 445, 465, 475, 525,
                    550, 575, 595, 960]
PAIRS = [0, 1, 2, 7, 8, 9, 14, 15, 16, 21, 22, 23, 34, 38, 39, 40, 41, 48, 55, 62, 69,
         76, 83, 90, 97, 104, 111, 118]


@pytest.fixture
def split_layout():
    return Layout([Register("ampacity", 5), Register("phase", 3)])


# ── registers ────────────────────────────────────────────────────────────────
def test_layout_places_registers_in_order(split_layout):
    assert split_layout.n_qubits == 8
    assert split_layout.names == ("ampacity", "phase")
    assert split_layout.qubits("ampacity") == (0, 1, 2, 3, 4)
    assert split_layout.qubits("phase") == (5, 6, 7)
    assert split_layout.register_of(0) == "ampacity"
    assert split_layout.register_of(6) == "phase"
    with pytest.raises(IndexError):
        split_layout.register_of(8)


def test_join_and_split(split_layout):
    assert split_layout.join({"ampacity": 3, "phase": 7}) == 227
    parts = split_layout.split(227)
    assert parts["ampacity"] == 3 and parts["phase"] == 7
    every = np.arange(2 ** split_layout.n_qubits)
    assert np.array_equal(split_layout.join(split_layout.split(every)), every)


def test_single_register_is_the_identity():
    layout = Layout([Register("index", 5)])
    every = np.arange(32)
    assert np.array_equal(layout.split(every)["index"], every)
    assert np.array_equal(layout.join({"index": every}), every)


def test_layout_rejects_bad_input(split_layout):
    with pytest.raises(ValueError):
        Layout([Register("a", 2), Register("a", 3)])
    with pytest.raises(ValueError):
        Layout([Register("a", 0)])
    with pytest.raises(ValueError):
        split_layout.join({"ampacity": 3, "phase": 8})          # 8 needs a 4th phase qubit
    with pytest.raises(KeyError):
        split_layout.join({"ampacity": 3})
    with pytest.raises(ValueError):
        split_layout.split(256)


def test_join_matches_qiskit_bit_order(split_layout):
    """A circuit preparing ampacity 3, phase 7 puts all probability on join(...)."""
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.quantum_info import Statevector

    regs = {r.name: QuantumRegister(r.n_qubits, r.name) for r in split_layout.registers}
    qc = QuantumCircuit(*regs.values())
    for name, value in {"ampacity": 3, "phase": 7}.items():
        for k in range(split_layout.sizes[name]):
            if value >> k & 1:
                qc.x(regs[name][k])
    probs = Statevector(qc).probabilities()
    assert probs.argmax() == split_layout.join({"ampacity": 3, "phase": 7}) == 227


# ── basis map ────────────────────────────────────────────────────────────────
@pytest.fixture
def vocabulary():
    return OutcomeVocabulary(AMPACITY_CLASSES, PAIRS)


def test_basis_map_lookups():
    m = BasisMap(Layout([Register("outcome", 5)]), np.arange(28))
    assert m.valid.sum() == 28 and not m.valid[28:].any()
    assert np.array_equal(m.decode([0, 16, 27, 30]), [0, 16, 27, -1])
    p, leak = m.outcome_probs(np.full(32, 1 / 32))
    assert len(p) == 28 and leak == pytest.approx(4 / 32)


def test_basis_map_rejects_bad_basis():
    layout = Layout([Register("outcome", 2)])
    with pytest.raises(ValueError):
        BasisMap(layout, [0, 1, 4])                              # 4 needs a third qubit
    with pytest.raises(ValueError):
        BasisMap(layout, [0, 1, 1])                              # two outcomes on one state


def test_conductor_bits():
    assert CONDUCTOR_BITS.tolist() == [1, 2, 4, 3, 6, 5, 7]     # a b c ab bc ac abc


@pytest.mark.parametrize("name, n_qubits, basis_16, leak", [
    ("index", 5, 16, 4 / 32),
    ("split", 8, 5 + (7 << 5), 228 / 256),                      # 325 A (class 5), abc
    ("phase_one_hot", 12, 5 + (64 << 5), 4068 / 4096),          # the same, one-hot: 1 << 6
])
def test_encodings(vocabulary, name, n_qubits, basis_16, leak):
    m = ENCODINGS[name](vocabulary)
    assert m.n_qubits == n_qubits and m.n_outcomes == 28
    assert m.basis[16] == basis_16
    assert np.array_equal(m.decode(m.basis), np.arange(28))
    assert m.valid.sum() == 28
    assert m.outcome_probs(np.full(2 ** n_qubits, 2.0 ** -n_qubits))[1] == pytest.approx(leak)


def _qcbm(vocabulary, **cfg):
    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.encoding import ContextEncoder
    from plugins.conditional.models.qcbm import QCBMModel
    return QCBMModel(ContextEncoder(vocabulary), QCBMConfig(**cfg))


@pytest.mark.parametrize("encoding, n_qubits",
                         [("index", 5), ("split", 8), ("phase_one_hot", 12)])
def test_qcbm_builds_its_circuit(vocabulary, encoding, n_qubits):
    model = _qcbm(vocabulary, encoding=encoding, n_layers=2)
    assert model.circuit.num_qubits == n_qubits
    n_rotations = len(ROTATIONS)
    assert len(model.theta) == 3 * n_qubits * n_rotations     # (2 layers + final block) per gate
    assert model.circuit.num_parameters == len(model.theta)   # every rotation has its own angle
    with pytest.raises(RuntimeError):
        model.outcome_probs()                                   # not fitted yet


def test_qcbm_rejects_unknown_names(vocabulary):
    with pytest.raises(ValueError):
        _qcbm(vocabulary, encoding="gray")
    with pytest.raises(ValueError):
        _qcbm(vocabulary, entanglement="nonexistent")


def test_qcbm_probabilities_sampling_and_checkpoint(vocabulary, tmp_path):
    """All angles 0: every shot is basis state 0, i.e. outcome 0 in the index encoding."""
    import torch
    from plugins.conditional.models import load_model

    model = _qcbm(vocabulary, n_layers=2)
    model._set_values(np.zeros(len(model.theta)))
    assert model.outcome_probs()[0] == pytest.approx(1.0) and model.leakage == pytest.approx(0.0)
    fields = {"parent": np.zeros(4, dtype=int)}
    assert np.allclose(model.log_prob(fields, {"outcome": np.zeros(4, dtype=int)}), 0.0)
    draws = model.sample(fields, np.random.default_rng(0))
    assert np.array_equal(draws, np.full(4, PAIRS[0]))
    with pytest.raises(ValueError):
        model.log_prob(fields, {"outcome": np.array([0, -1, 0, 0])})

    path = tmp_path / "qcbm.pt"
    torch.save(model.state(), path)
    again = load_model(str(path))
    assert again.name == "qcbm" and np.allclose(again.outcome_probs(), model.outcome_probs())


def test_qcbm_fit_passes_the_marginal_to_the_trainer(vocabulary, monkeypatch):
    from plugins.conditional.quantum import trainer

    seen = {}

    def fake_train(circuit, basis_map, target, config):
        seen["target"] = target
        return np.zeros(len(circuit.parameters)), [1.0, 0.5]

    monkeypatch.setattr(trainer, "train", fake_train, raising=False)
    model = _qcbm(vocabulary, n_layers=1)
    outcomes = np.array([0, 0, 0, 16, -1])                       # -1 is dropped
    model.fit({"parent": np.zeros(5, dtype=int)}, {"outcome": outcomes})
    assert len(seen["target"]) == 28 and seen["target"].sum() == pytest.approx(1.0)
    assert seen["target"][0] > seen["target"][16] > seen["target"][1]
    assert model.history == [1.0, 0.5] and model.outcome_probs()[0] == pytest.approx(1.0)


def test_split_encoding_never_uses_phase_zero(vocabulary):
    m = ENCODINGS["split"](vocabulary)
    parts = m.layout.split(m.basis)
    assert (parts["phase"] > 0).all()
    assert np.array_equal(parts["ampacity"], np.array(PAIRS) // 7)


def test_phase_one_hot_sets_exactly_one_phase_qubit(vocabulary):
    """One qubit per phase code, so every valid pattern has Hamming weight 1."""
    m = ENCODINGS["phase_one_hot"](vocabulary)
    parts = m.layout.split(m.basis)
    assert (parts["phase"] > 0).all()
    assert ((parts["phase"] & (parts["phase"] - 1)) == 0).all()     # a power of two
    assert np.array_equal(parts["phase"], 1 << (np.array(PAIRS) % 7))
    assert np.array_equal(parts["ampacity"], np.array(PAIRS) // 7)


# ── MMD loss ─────────────────────────────────────────────────────────────────
def test_kernel_matrix_matches_liu_wang_on_two_qubits():
    from plugins.conditional.quantum.trainer import kernel_matrix

    K = kernel_matrix(2, (0.5, 1.0, 2.0, 4.0))
    d1 = np.mean([np.exp(-1 / (2 * s)) for s in (0.5, 1, 2, 4)])
    d2 = np.mean([np.exp(-2 / (2 * s)) for s in (0.5, 1, 2, 4)])
    expected = np.array([[1, d1, d1, d2], [d1, 1, d2, d1], [d1, d2, 1, d1], [d2, d1, d1, 1]])
    assert np.allclose(K, expected)
    assert np.linalg.eigvalsh(kernel_matrix(8, (0.5, 1.0, 2.0, 4.0))).min() > 0


@pytest.mark.parametrize("encoding", ["index", "split"])
def test_full_target_puts_the_outcomes_at_their_basis_states(vocabulary, encoding):
    from plugins.conditional.quantum.trainer import full_target

    m = ENCODINGS[encoding](vocabulary)
    target = np.random.default_rng(0).dirichlet(np.ones(m.n_outcomes))
    full = full_target(m, target)
    assert len(full) == 2 ** m.n_qubits and full.sum() == pytest.approx(1.0)
    assert np.allclose(full[m.basis], target) and np.all(full[~m.valid] == 0)


def test_mmd_gradient_matches_finite_differences():
    from plugins.conditional.quantum.ansatz import build_circuit
    from plugins.conditional.quantum.entanglement import linear
    from plugins.conditional.quantum.trainer import full_target, kernel_matrix, mmd_gradient, mmd_loss

    layout = Layout([Register("outcome", 3)])
    m = BasisMap(layout, np.arange(5))
    qc, theta = build_circuit(3, 2, linear(layout))
    K = kernel_matrix(3, (0.5, 1.0, 2.0, 4.0))
    q = full_target(m, np.array([0.4, 0.3, 0.15, 0.1, 0.05]))
    assert mmd_loss(np.zeros(len(theta)), qc, K, q) > 0
    values = np.random.default_rng(1).uniform(0, 2 * np.pi, len(theta))
    h, fd = 1e-5, np.zeros(len(theta))
    for i in range(len(theta)):
        e = np.zeros(len(theta)); e[i] = h
        fd[i] = (mmd_loss(values + e, qc, K, q) - mmd_loss(values - e, qc, K, q)) / (2 * h)
    assert np.allclose(mmd_gradient(values, qc, K, q), fd, atol=1e-7)


def test_loss_and_gradient_follows_the_configured_loss():
    """The config names the loss, the default is MMD, and an unknown name is refused."""
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.ansatz import build_circuit
    from plugins.conditional.quantum.entanglement import linear
    from plugins.conditional.quantum.trainer import kl_loss, loss_and_gradient

    layout = Layout([Register("outcome", 3)])
    m = BasisMap(layout, np.arange(5))
    qc, theta = build_circuit(3, 2, linear(layout))
    target = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    values = np.random.default_rng(2).uniform(0, 2 * np.pi, len(theta))

    assert QCBMConfig().loss == "mmd"
    mmd_fn, _ = loss_and_gradient(qc, m, target, QCBMConfig())
    kl_fn, _ = loss_and_gradient(qc, m, target, replace(QCBMConfig(), loss="kl"))
    assert kl_fn(values) == pytest.approx(kl_loss(values, qc, m, target))
    assert mmd_fn(values) < 1 < kl_fn(values)          # a squared distance, against bits
    with pytest.raises(ValueError, match="unknown loss"):
        loss_and_gradient(qc, m, target, replace(QCBMConfig(), loss="js"))


def test_a_checkpoint_without_a_loss_field_is_read_as_kl(tmp_path):
    """Checkpoints predate the loss setting; they must not inherit today's default."""
    import torch

    from plugins.conditional.models import load_model

    recorded = os.path.join(CHECKPOINT_ROOT, "conditional", "qcbm_index.pt")
    if not os.path.exists(recorded):
        pytest.skip("no recorded checkpoint on this machine")
    state = torch.load(recorded, weights_only=False)
    assert "loss" not in state["qcbm"], "this test only means anything for an old checkpoint"
    assert load_model(recorded).config.loss == "kl"


@pytest.mark.parametrize("loss_name", ["mmd", "kl"])
def test_train_runs_a_few_steps_and_returns_a_history(loss_name):
    """Exercise train() itself: the unit tests above never called it, so a name that
    shadowed a module-level function inside it went unnoticed."""
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.ansatz import build_circuit
    from plugins.conditional.quantum.entanglement import linear
    from plugins.conditional.quantum.trainer import train

    layout = Layout([Register("outcome", 3)])
    m = BasisMap(layout, np.arange(5))
    qc, theta = build_circuit(3, 2, linear(layout))
    target = np.array([0.4, 0.3, 0.15, 0.1, 0.05])

    cfg = replace(QCBMConfig(), loss=loss_name, iterations=3, seed=0)
    values, history = train(qc, m, target, cfg)
    assert len(values) == len(theta)
    assert len(history) == 3 and all(np.isfinite(history))
    assert history[-1] < history[0]                   # three Adam steps should help


def test_train_returns_the_best_angles_not_the_last():
    """A run that ends mid-oscillation must not report where the last step happened to
    leave it: the angles that come back are the ones that scored lowest."""
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.ansatz import build_circuit
    from plugins.conditional.quantum.entanglement import linear
    from plugins.conditional.quantum.executor import probabilities
    from plugins.conditional.quantum.trainer import loss_and_gradient, train

    layout = Layout([Register("outcome", 3)])
    m = BasisMap(layout, np.arange(5))
    qc, theta = build_circuit(3, 2, linear(layout))
    target = np.array([0.4, 0.3, 0.15, 0.1, 0.05])

    # a learning rate far too large, so the run bounces instead of settling
    cfg = replace(QCBMConfig(), loss="mmd", iterations=40, lr=2.0, seed=0)
    values, history = train(qc, m, target, cfg)
    assert min(history) < history[-1], "this test needs a run that ends above its best"

    loss_fn, _ = loss_and_gradient(qc, m, target, cfg)
    assert loss_fn(values) == pytest.approx(min(history))


# ── the learning-rate schedule ───────────────────────────────────────────────
def test_step_size_none_holds_the_learning_rate():
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.trainer import step_size

    cfg = replace(QCBMConfig(), lr=0.05, iterations=1000, lr_schedule="none")
    assert [step_size(cfg, t) for t in (1, 500, 1000)] == [0.05, 0.05, 0.05]


def test_step_size_cosine_runs_from_lr_down_to_the_floor():
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.trainer import step_size

    cfg = replace(QCBMConfig(), lr=0.05, iterations=1000,
                  lr_schedule="cosine", lr_floor=0.01)
    sizes = [step_size(cfg, t) for t in range(1, 1001)]
    assert sizes[0] == pytest.approx(0.05)                  # full size at the first step
    assert sizes[-1] == pytest.approx(0.05 * 0.01)          # the floor at the last
    assert all(a >= b for a, b in zip(sizes, sizes[1:]))     # and never rises on the way
    assert sizes[499] == pytest.approx(0.05 * 0.505, rel=1e-2)   # half way, half way down


def test_step_size_rejects_an_unknown_schedule():
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.trainer import step_size

    cfg = replace(QCBMConfig(), lr_schedule="linear")
    with pytest.raises(ValueError, match="unknown lr_schedule"):
        step_size(cfg, 1)


def test_cosine_decay_settles_a_run_that_otherwise_bounces():
    """The point of the schedule: the same circuit, seed and budget, with and without it.

    Adam's step is about ``lr`` radians however small the gradient gets, so a run that
    reaches its basin keeps stepping out of it.  Annealing lr leaves the descent alone and
    quiets the end, so the last steps sit near the run's best instead of rattling above it.
    """
    from dataclasses import replace

    from plugins.conditional.config import QCBMConfig
    from plugins.conditional.quantum.ansatz import build_circuit
    from plugins.conditional.quantum.entanglement import linear
    from plugins.conditional.quantum.trainer import train

    layout = Layout([Register("outcome", 3)])
    m = BasisMap(layout, np.arange(5))
    qc, _ = build_circuit(3, 2, linear(layout))
    target = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    base = replace(QCBMConfig(), loss="mmd", iterations=120, lr=0.5, seed=3)

    _, fixed = train(qc, m, target, base)
    _, cosine = train(qc, m, target, replace(base, lr_schedule="cosine", lr_floor=0.01))

    def rattle(history):             # how far the final steps sit above the run's best
        return max(history[-10:]) / min(history)

    # the premise: this circuit, lr and seed do bounce at a fixed step size
    assert rattle(fixed) > 10
    # the guarantee: with the step annealed, the end of the run is the bottom of it.  The
    # ratio between the two is not asserted -- it depends on how badly the fixed run
    # happened to blow up, which is 2x on one seed here and 600x on another.
    assert rattle(cosine) < 1.1
    assert cosine[-1] == pytest.approx(min(cosine), rel=1e-6)
