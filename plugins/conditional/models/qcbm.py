"""
Quantum circuit Born machine (QCBM) for the outcome of a node.

The unconditional baseline: one circuit learns the distribution of the 28
outcomes over all training nodes and ignores the context.  It plugs into the
same interface as the table and the MLP, so training, generation and
evaluation treat it like any other conditional model.

How the pieces fit (one per file in ``plugins/conditional/quantum``):

    basis.py         outcomes <-> measurement results       (QCBMConfig.encoding)
    entanglement.py  which qubit pairs get a CX gate          (QCBMConfig.entanglement)
    ansatz.py        the circuit with its angle placeholders  (QCBMConfig.n_layers)
    executor.py      angle values -> 2**n probabilities
    trainer.py       target + circuit -> fitted angle values  (training settings)

Probability on measurement results that stand for no outcome (leakage) is
removed by renormalising over the 28 outcomes.  For sampling this is the same
as discarding such results and measuring again.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from plugins.conditional.config import ContextConfig, QCBMConfig
from plugins.conditional.encoding import ContextEncoder, OutcomeVocabulary
from plugins.conditional.models.base import ConditionalModel, draw
from plugins.conditional.models.table import marginal
from plugins.conditional.quantum import entanglement
from plugins.conditional.quantum.ansatz import build_circuit
from plugins.conditional.quantum.basis import ENCODINGS
from plugins.conditional.quantum.executor import probabilities


class QCBMModel(ConditionalModel):
    """p(outcome) from a parameterised circuit; the context is ignored."""

    name = "qcbm"

    def __init__(self, encoder: ContextEncoder, config: QCBMConfig | None = None):
        super().__init__(encoder)
        self.config = config or QCBMConfig()
        cfg = self.config
        if cfg.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {cfg.encoding!r}; known: {sorted(ENCODINGS)}")
        make_pairs = getattr(entanglement, cfg.entanglement, None)
        if not callable(make_pairs):
            raise ValueError(f"no entanglement function {cfg.entanglement!r} "
                             f"in plugins.conditional.quantum.entanglement")

        #: outcomes <-> measurement results
        self.basis_map = ENCODINGS[cfg.encoding](self.vocabulary)
        #: qubit pairs that get a CX gate in every layer
        self.pairs = make_pairs(self.basis_map.layout)
        self.circuit, self.theta = build_circuit(self.basis_map.n_qubits, cfg.n_layers, self.pairs)
        #: fitted angle values, one per entry of ``theta``; None until fit
        self.values: np.ndarray | None = None
        #: whatever the trainer reports per step (e.g. the loss), filled by fit
        self.history: list = []
        self._probs: np.ndarray | None = None
        self._leakage: float | None = None

    # ── probabilities ────────────────────────────────────────────────────────
    def _set_values(self, values) -> None:
        """Store fitted angles and cache the outcome probabilities they give."""
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.theta),):
            raise ValueError(f"expected {len(self.theta)} angle values, got shape {values.shape}")
        self.values = values
        p, self._leakage = self.basis_map.outcome_probs(probabilities(self.circuit, values))
        if p.sum() <= 0:
            raise ValueError("the circuit puts no probability on any outcome")
        self._probs = p / p.sum()

    def outcome_probs(self) -> np.ndarray:
        """Probabilities of the 28 outcomes, renormalised over the outcomes [n_outcomes]."""
        if self._probs is None:
            raise RuntimeError("QCBMModel is not fitted; call fit() or from_state()")
        return self._probs

    @property
    def leakage(self) -> float:
        """Probability the circuit puts on measurement results with no outcome."""
        self.outcome_probs()
        return self._leakage

    # ── fitting ──────────────────────────────────────────────────────────────
    def fit(self, fields, targets) -> "QCBMModel":
        """Learn the outcome distribution of all training nodes; the context is not used.

        The target is the table's marginal, so the QCBM and the unconditional
        table learn the same distribution.  Rows with an unseen pair (outcome -1)
        are dropped, as for the joint table.
        """
        from plugins.conditional.quantum.trainer import train      # imported late: work in progress

        outcomes = targets["outcome"][targets["outcome"] >= 0]
        target = marginal(outcomes, self.vocabulary.n_outcomes)
        values, history = train(self.circuit, self.basis_map, target, self.config)
        self.history = [float(h) if np.isscalar(h) else h for h in history]
        self._set_values(values)
        return self

    # ── ConditionalModel ─────────────────────────────────────────────────────
    def log_prob(self, fields, targets) -> np.ndarray:
        if np.any(targets["outcome"] < 0):
            raise ValueError("outcome -1 is a pair never seen in training; "
                             "the circuit has no basis state for it")
        p = self.outcome_probs()[targets["outcome"]]
        return np.log(np.maximum(p, 1e-300))                    # an exact 0 would give -inf

    def raw_probs(self, fields) -> np.ndarray:
        """The circuit's own probabilities, the leaked part missing; the same in every row."""
        n_rows = len(next(iter(fields.values())))
        return np.tile(self.outcome_probs() * (1.0 - self.leakage), (n_rows, 1))

    def sample(self, fields, rng: np.random.Generator) -> np.ndarray:
        n_rows = len(next(iter(fields.values())))
        probs = np.broadcast_to(self.outcome_probs(), (n_rows, self.vocabulary.n_outcomes))
        return self.vocabulary.pairs[draw(probs, rng)]

    def state(self) -> dict:
        if self.values is None:
            raise RuntimeError("QCBMModel is not fitted; nothing to save")
        return {"model": self.name,
                "vocabulary": self.vocabulary.state(),
                "context": asdict(self.encoder.config),
                "qcbm": asdict(self.config),
                "values": self.values.tolist(),
                "history": self.history}

    @classmethod
    def from_state(cls, state: dict) -> "QCBMModel":
        vocabulary = OutcomeVocabulary.from_state(state["vocabulary"])
        context = dict(state["context"])
        context["subtree_edges"] = tuple(context["subtree_edges"])    # frozen config: tuple
        encoder = ContextEncoder(vocabulary, ContextConfig(**context))
        qcbm = dict(state["qcbm"])
        # A checkpoint written before the loss was configurable was trained on
        # cross-entropy.  Without this it would inherit whatever the default is today and
        # misreport which loss produced it.
        qcbm.setdefault("loss", "kl")
        if "mmd_sigmas" in qcbm:
            qcbm["mmd_sigmas"] = tuple(qcbm["mmd_sigmas"])           # frozen config: tuple
        model = cls(encoder, QCBMConfig(**qcbm))
        model._set_values(state["values"])
        model.history = list(state.get("history", []))
        return model
