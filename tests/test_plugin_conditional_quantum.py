"""Tests for the quantum building blocks of the conditional plugin."""

import numpy as np
import pytest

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


@pytest.mark.parametrize("encoding, n_qubits", [("index", 5), ("split", 8)])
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
