"""
Places the conditional models' outcomes on the basis states of a circuit.

The vocabulary (``plugins.conditional.encoding``) maps attributes to the 28
outcomes; this module maps those outcomes to the circuit's measurement results.
A circuit on n qubits gives 2**n probabilities; :class:`BasisMap` says which of
them belongs to which outcome, and which belong to none (leakage).

Three encodings:

    index          one register; result k is outcome k (5 qubits for 28 outcomes)
    split          an ampacity register (class number) and a phase register with one
                   qubit per conductor (a = 1, b = 2, c = 4, abc = 7); 8 qubits
    phase_one_hot  the same ampacity register, and one qubit per phase *code*, so
                   exactly one of the 7 is set (a = 1, b = 2, ... abc = 64); 12 qubits.
                   Every phase pattern is then one Hamming step from every other,
                   where under ``split`` ab and c are three steps apart.

A new encoding is one function ``vocabulary -> BasisMap`` added to ENCODINGS.
"""

from __future__ import annotations

import numpy as np

from plugins.conditional.encoding import N_PHASES, OutcomeVocabulary
from plugins.conditional.quantum.registers import Layout, Register
from plugins.distribution.config import PHASE_LABELS

#: conductor bits per phase code: a -> 1, b -> 2, c -> 4, ab -> 3, bc -> 6, ac -> 5, abc -> 7
CONDUCTOR_BITS = np.array([sum(1 << "abc".index(ch) for ch in label) for label in PHASE_LABELS])


class BasisMap:
    """Outcome to basis state, for a given layout of registers."""

    def __init__(self, layout: Layout, basis: np.ndarray):
        self.layout = layout
        self.basis = np.asarray(basis, dtype=np.int64)      # [n_outcomes]
        self.n_qubits = layout.n_qubits
        self.n_outcomes = len(self.basis)
        n_states = 1 << self.n_qubits

        # Check basis state and uniqueness
        if not np.all((0 <= self.basis) & (self.basis < n_states)):
            raise ValueError("Basis states must be in range [0, 2^n_qubits)")
        if len(np.unique(self.basis)) != self.n_outcomes:
            raise ValueError("Basis states must be unique")

        # True where a basis state stands for an outcome
        self.valid = np.zeros(n_states, dtype=bool)
        self.valid[self.basis] = True
        # outcome of every basis state, -1 where there is none
        self.outcome_of_basis = np.full(n_states, -1, dtype=np.int64)
        self.outcome_of_basis[self.basis] = np.arange(self.n_outcomes)

    def outcome_probs(self, probs) -> tuple[np.ndarray, float]:
        """Circuit probabilities [2**n] -> (outcome probabilities [n_outcomes], leaked mass).

        The outcome probabilities are not renormalised: they sum to 1 - leakage.
        """
        probs = np.asarray(probs, dtype=float)
        p = probs[self.basis]
        return p, float(1.0 - p.sum())

    def decode(self, indices) -> np.ndarray:
        """Measured basis states -> outcome indices; -1 for a basis state with no outcome."""
        return self.outcome_of_basis[np.asarray(indices, dtype=np.int64)]


# ── encodings ────────────────────────────────────────────────────────────────
def index_encoding(vocabulary: OutcomeVocabulary) -> BasisMap:
    """One register; basis state k is outcome k."""
    n = vocabulary.n_outcomes
    n_qubits = max(1, (n - 1).bit_length())                 # smallest q with 2**q >= n
    layout = Layout([Register("outcome", n_qubits)])
    return BasisMap(layout, np.arange(n))


def split_encoding(vocabulary: OutcomeVocabulary) -> BasisMap:
    """Ampacity class on one register, one qubit per conductor on another."""
    amp_class = vocabulary.pairs // N_PHASES
    phase_code = vocabulary.pairs % N_PHASES
    n_amp_qubits = max(1, (vocabulary.n_ampacity - 1).bit_length())
    layout = Layout([Register("ampacity", n_amp_qubits), Register("phase", 3)])
    basis = layout.join({"ampacity": amp_class, "phase": CONDUCTOR_BITS[phase_code]})
    return BasisMap(layout, basis)


def phase_one_hot_encoding(vocabulary: OutcomeVocabulary) -> BasisMap:
    """Ampacity class on one register, one qubit per phase code on another.

    The phase register holds ``1 << phase_code`` rather than the conductor bits, so
    every valid pattern has Hamming weight 1 and no two phases differ by more than two
    bits.  It costs four more qubits than ``split`` (4068 of 4096 states carry no
    outcome) and is the encoding to use when the kernel's notion of "nearby" should not
    rank one phase as closer to another.
    """
    amp_class = vocabulary.pairs // N_PHASES
    phase_code = vocabulary.pairs % N_PHASES
    n_amp_qubits = max(1, (vocabulary.n_ampacity - 1).bit_length())
    layout = Layout([Register("ampacity", n_amp_qubits), Register("phase", N_PHASES)])
    basis = layout.join({"ampacity": amp_class, "phase": np.left_shift(1, phase_code)})
    return BasisMap(layout, basis)


#: name -> function building the BasisMap from the vocabulary
ENCODINGS = {"index": index_encoding, "split": split_encoding,
             "phase_one_hot": phase_one_hot_encoding}
