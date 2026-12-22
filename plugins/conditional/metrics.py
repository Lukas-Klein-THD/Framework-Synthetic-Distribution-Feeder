"""The metric set of every experiment (E1 - E3): lTV, KL, TV and leakage.

    leakage   probability a model puts on results that stand for no outcome
    ltv       total variation with that probability as one further bin; the main result
    kl        KL(data || model) in bits, the leaked probability charged; the one that
              notices an outcome the model has all but ruled out
    tv        total variation after renormalising over the outcomes: the shape alone

``ltv`` with its single bin equals the total variation over all 2**n measurement results
(Coyle et al. 2020; Kiss et al. 2022), because the data has nothing on any of the invalid
ones.  It always lies between ``leakage`` and ``leakage + (1 - leakage) * tv``, so the last
two are its breakdown rather than independent evidence.

E1 compares one distribution with the training marginal: :func:`outcome_scores`.  E2 and
E3 compare one distribution per context: :class:`ContextReference`, which holds the
context fixed for every model it scores.
"""
import numpy as np

#: what a score dict holds, in the order the tables show it
METRICS = ("ltv", "kl", "tv", "leakage")
#: guards an exact 0 inside a log and nothing else, as models/base.py does: a failing
#: circuit puts about 1e-64 on some outcomes, so a larger floor would hide exactly that
TINY = 1e-300


def total_variation(p, q) -> float:
    """Half the L1 distance: the largest disagreement on any single event, in [0, 1]."""
    return float(0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def leakage_total_variation(p, leakage: float, target) -> float:
    """Total variation with leakage as one further bin, which the target leaves empty.

    ``p`` is renormalised over the outcomes, as ``QCBMModel.outcome_probs`` returns it.
    """
    kept = np.asarray(p, float) * (1.0 - leakage)
    return total_variation(np.append(kept, leakage), np.append(np.asarray(target, float), 0.0))


def kl_divergence(target, p, leakage: float = 0.0) -> float:
    """KL(target || p) in bits, data first, with the leaked probability charged.

    ``p`` is renormalised over the outcomes.  With ``leakage`` given this is the KL over
    all measurement results: an invalid one has no data on it and adds nothing, but what
    it holds is missing from the outcomes, which costs ``-log2(1 - leakage)``.
    """
    target = np.asarray(target, float)
    raw = np.asarray(p, float) * (1.0 - leakage)
    seen = target > 0                                       # 0 log 0 is 0
    return float(np.sum(target[seen] * np.log2(target[seen] / np.maximum(raw[seen], TINY))))


def outcome_scores(p, leakage: float, target) -> dict[str, float]:
    """All four metrics of one outcome distribution against ``target`` (E1)."""
    return {"ltv": leakage_total_variation(p, leakage, target),
            "kl": kl_divergence(target, p, leakage),
            "tv": total_variation(p, target),
            "leakage": float(leakage)}


def conditional_entropy(contexts, outcomes) -> float:
    """Entropy in bits of ``outcomes`` given ``contexts``, from their counts.

    This is the constant between a likelihood and a divergence: for any model that reads
    no more than ``contexts``, mean bits per row - this = KL(data || model) per row.
    """
    cells = np.stack([np.asarray(contexts), np.asarray(outcomes)], axis=1)
    _, cell_counts = np.unique(cells, axis=0, return_counts=True)
    _, context_counts = np.unique(cells[:, 0], return_counts=True)
    plogp = lambda n: float(np.sum(n * np.log2(n)))
    return (plogp(context_counts) - plogp(cell_counts)) / len(cells)


class ContextReference:
    """The outcomes of a split per context, with one context for every model (E2, E3).

    A model scored on its own context cannot be ranked: R1 reads none, is compared with
    the overall shares only, and comes out ahead of models that know far more.  Here every
    model answers for the contexts of ``encoder``, the richest in the comparison, and each
    metric is the average over those contexts weighted by their nodes.

    The shares come from few nodes per context, so even the true model scores above 0:
    quote :meth:`floor` beside the result.  The differences in ``kl`` between models do
    not depend on that, and rank as the held-out likelihood does.
    """

    def __init__(self, encoder, feeders, seed: int = 0):
        fields, targets = encoder.encode_feeders(feeders, np.random.default_rng(seed))
        known = targets["outcome"] >= 0
        outcomes = targets["outcome"][known]
        ids = encoder.index(fields)[known]
        _, first, row = np.unique(ids, return_index=True, return_inverse=True)

        self.names = encoder.active
        self.pairs = encoder.vocabulary.pairs
        #: the context fields, one row per distinct context
        self.fields = {name: values[known][first] for name, values in fields.items()}
        #: nodes per context and outcome [n_contexts, n_outcomes]
        self.counts = np.zeros((len(first), encoder.vocabulary.n_outcomes))
        np.add.at(self.counts, (row.ravel(), outcomes), 1)
        self.entropy = conditional_entropy(ids, outcomes)

    def _probs(self, model) -> np.ndarray:
        extra = [name for name in model.encoder.active if name not in self.names]
        if extra:
            raise ValueError(f"the model reads {extra}, which the reference context "
                             f"{self.names} lacks: build the reference on a richer context "
                             f"and score every model again")
        if not np.array_equal(model.vocabulary.pairs, self.pairs):
            raise ValueError("the model was fitted on another outcome vocabulary")
        return model.raw_probs(self.fields)

    @staticmethod
    def _compare(counts: np.ndarray, raw: np.ndarray) -> dict[str, float]:
        """``raw`` [n_contexts, n_outcomes] sums to 1 - leakage per row."""
        nodes = counts.sum(1)
        weight = nodes / nodes.sum()
        share = counts / np.maximum(nodes, 1)[:, None]
        kept = raw.sum(1)
        leakage = np.clip(1.0 - kept, 0.0, 1.0)
        seen = share > 0
        kl = np.zeros_like(share)
        kl[seen] = share[seen] * np.log2(share[seen] / np.maximum(raw[seen], TINY))
        return {"ltv": float(weight @ (0.5 * (np.abs(raw - share).sum(1) + leakage))),
                "kl": float(weight @ kl.sum(1)),
                "tv": float(weight @ (0.5 * np.abs(raw / kept[:, None] - share).sum(1))),
                "leakage": float(weight @ leakage)}

    def score(self, model) -> dict[str, float]:
        """All four metrics of ``model``, averaged over the contexts."""
        return self._compare(self.counts, self._probs(model))

    def floor(self, model, rng: np.random.Generator) -> dict[str, float]:
        """What ``model`` would score here if it were exactly right.

        As many outcomes as each context has nodes are drawn from the model itself, one
        independent draw per node, and the model is scored against those.
        """
        raw = self._probs(model)
        drawn = rng.multinomial(self.counts.sum(1).astype(int),
                                raw / raw.sum(1, keepdims=True))
        return self._compare(drawn.astype(float), raw)
