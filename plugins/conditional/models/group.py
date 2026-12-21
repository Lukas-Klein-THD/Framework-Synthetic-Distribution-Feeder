"""
R6: a back-off table over whole sibling groups.

Same estimator as :class:`BackoffTable`, with the unit changed from one node to
one sibling group.  Where R1-R5 estimate p(outcome | context) over 28 outcomes,
R6 estimates p(outcome tuple | context) over the tuples a group of k children
can take, with one table per group size k: a group of two and a group of three
have different alphabets, so k does not back off, it partitions the model.

Within one k the back-off runs as everywhere else:

    level 0   the base: the k children drawn independently from the training
              marginal, which is defined for all 28**k tuples
    level 1   + the parent's (ampacity class, phase)
    level 2   + the children's subtree-size bins, as a tuple

    p_l = (counts_l + beta * p_(l-1)) / (n_l + beta)

Two properties follow from the base being the independent product rather than a
vector over the observed tuples.  R6 is a proper distribution over every tuple in
28**k, so a group whose tuple never occurred in training still has a probability
and costs finitely many bits; and with both levels switched off R6 *is* the
independent model, which makes it the thing a joint model has to beat.

The counts are sparse: a context holds at most as many distinct tuples as it has
groups, so storing (context, tuple) pairs keeps a checkpoint small where a dense
[contexts, tuples] table would not.

This is deliberately **not** a :class:`ConditionalModel`: its rows are groups, so
``sample`` returns k value codes per row and :func:`generator.walk`, which asks a
model for one node at a time, cannot drive it.  It is registered in ``MODELS`` all
the same, so ``load_model`` rebuilds it like any other checkpoint.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from plugins.conditional.config import ContextConfig, GroupConfig
from plugins.conditional.encoding import ContextEncoder, OutcomeVocabulary
from plugins.conditional.grouping import GroupRows, GroupVocabulary
from plugins.conditional.models.base import draw


def _lookup(sorted_keys: np.ndarray, values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """``values`` where ``wanted`` is in ``sorted_keys``, 0 elsewhere, [n_rows]."""
    out = np.zeros(len(wanted))
    if not len(sorted_keys):
        return out
    position = np.clip(np.searchsorted(sorted_keys, wanted), 0, len(sorted_keys) - 1)
    hit = sorted_keys[position] == wanted
    out[hit] = values[position[hit]]
    return out


class _GroupBackoff:
    """p(tuple | context) for one group size: the base and one sparse table per level."""

    def __init__(self, k: int, n_tuples: int, beta: float):
        self.k = k
        self.n_tuples = n_tuples
        self.beta = beta
        self.levels: list[dict] = []           # set by fit: one sparse table per level

    def fit(self, context_ids: list[np.ndarray], codes: np.ndarray) -> "_GroupBackoff":
        """Count tuples per context, one level at a time.

        ``context_ids`` is one [n_groups] array per level, coarsest first; ``codes``
        the groups' tuple codes.  A group whose tuple is not in the alphabet
        (code -1) is left out of the counts, exactly as the joint node-wise table
        leaves out a pair that is not in the vocabulary.
        """
        keep = codes >= 0
        self.levels = []
        for level_ids in context_ids:
            ids, code = level_ids[keep], codes[keep]
            cell_keys, cell_counts = np.unique(ids * self.n_tuples + code, return_counts=True)
            context_keys, context_counts = np.unique(ids, return_counts=True)
            self.levels.append({"cell_keys": cell_keys,
                                "cell_counts": cell_counts.astype(float),
                                "context_keys": context_keys,
                                "context_counts": context_counts.astype(float)})
        return self

    def prob(self, context_ids: list[np.ndarray], codes: np.ndarray,
             base: np.ndarray) -> np.ndarray:
        """p(tuple) per row [n_rows], smoothed from ``base`` up through every level."""
        probs = base
        for level, ids in zip(self.levels, context_ids):
            counts = _lookup(level["cell_keys"], level["cell_counts"],
                             ids * self.n_tuples + np.maximum(codes, 0))
            counts = np.where(codes >= 0, counts, 0.0)       # an unseen tuple was never counted
            total = _lookup(level["context_keys"], level["context_counts"], ids)
            probs = (counts + self.beta * probs) / (total + self.beta)
        return probs

    def probs_over_alphabet(self, context_ids: list[np.ndarray],
                            base: np.ndarray) -> np.ndarray:
        """p of every tuple in the alphabet, [n_rows, n_tuples], for sampling.

        The rows do not sum to 1: what is missing is the mass of the tuples that
        never occurred, which :meth:`GroupTable.sample` draws from the base.
        """
        n_rows = len(context_ids[0]) if context_ids else 1
        probs = np.tile(base, (n_rows, 1))
        for level, ids in zip(self.levels, context_ids):
            # the cells of one context are a contiguous run of cell_keys, because a key is
            # context * n_tuples + code: take each row's run and scatter it into its row
            cells = level["cell_keys"]
            first = np.searchsorted(cells, ids * self.n_tuples)
            last = np.searchsorted(cells, (ids + 1) * self.n_tuples)
            per_row = last - first
            flat = np.arange(per_row.sum()) - np.repeat(per_row.cumsum() - per_row, per_row)
            taken = np.repeat(first, per_row) + flat
            counts = np.zeros_like(probs)
            counts[np.repeat(np.arange(n_rows), per_row), cells[taken] % self.n_tuples] = \
                level["cell_counts"][taken]
            total = _lookup(level["context_keys"], level["context_counts"], ids)[:, None]
            probs = (counts + self.beta * probs) / (total + self.beta)
        return probs

    def state(self) -> dict:
        return {"k": self.k, "n_tuples": self.n_tuples, "beta": self.beta,
                "levels": [{name: value.tolist() for name, value in level.items()}
                           for level in self.levels]}

    @classmethod
    def from_state(cls, state: dict) -> "_GroupBackoff":
        backoff = cls(state["k"], state["n_tuples"], state["beta"])
        backoff.levels = [{"cell_keys": np.array(level["cell_keys"], dtype=np.int64),
                           "cell_counts": np.array(level["cell_counts"]),
                           "context_keys": np.array(level["context_keys"], dtype=np.int64),
                           "context_counts": np.array(level["context_counts"])}
                          for level in state["levels"]]
        return backoff


class GroupTable:
    """p(outcome tuple | parent, subtree bins) for a whole sibling group."""

    name = "group_table"

    def __init__(self, encoder: ContextEncoder, groups: GroupVocabulary | None = None,
                 config: GroupConfig | None = None):
        self.encoder = encoder
        self.groups = groups or GroupVocabulary()
        self.config = config or GroupConfig()
        self.marginal = None                   # [n_outcomes], set by fit: the base
        self.tables: dict[int, _GroupBackoff] = {}

    @property
    def vocabulary(self) -> OutcomeVocabulary:
        return self.encoder.vocabulary

    # ── the context of a group ───────────────────────────────────────────────
    def context_ids(self, rows: GroupRows, which: np.ndarray, k: int) -> list[np.ndarray]:
        """One [n_rows] context id per back-off level, coarsest first.

        The parent's value code identifies level 1; level 2 adds the children's
        subtree bins as a mixed-radix number, so a group of two whose children are
        bins (3, 1) is a different context from one whose children are (1, 3).
        """
        ids = []
        parent = rows.parent_code[which]
        if self.config.use_parent:
            ids.append(parent)
        if self.config.use_subtree_tuple:
            bins = rows.subtree_bin[which, :k]
            radix = self.encoder.config.n_subtree_bins
            profile = np.zeros(len(parent), dtype=np.int64)
            for column in range(k):
                profile = profile * radix + bins[:, column]
            base = parent if self.config.use_parent else np.zeros_like(profile)
            ids.append(base * radix**k + profile)
        return ids

    def _base(self, rows: GroupRows, which: np.ndarray, k: int) -> np.ndarray:
        """The independent base: the k children drawn from the training marginal."""
        outcomes = rows.outcome[which, :k]
        probs = np.ones(len(which))
        for column in range(k):
            probs = probs * self.marginal[outcomes[:, column]]
        return probs

    # ── fitting and scoring ──────────────────────────────────────────────────
    def fit(self, rows: GroupRows) -> "GroupTable":
        members = rows.outcome[rows.outcome >= 0]
        self.marginal = np.bincount(members, minlength=self.vocabulary.n_outcomes) / len(members)
        self.groups = GroupVocabulary().fit(rows, self.vocabulary.n_outcomes)

        self.tables = {}
        for k in self.groups.sizes:
            if k not in self.config.sizes:
                continue                       # not a size R6 models
            which = rows.of_size(k)
            codes = self.groups.encode(k, rows.outcome[which, :k])
            self.tables[k] = _GroupBackoff(k, self.groups.n_tuples(k), self.config.beta).fit(
                self.context_ids(rows, which, k), codes)
        return self

    def _check_fitted(self) -> None:
        if self.marginal is None:
            raise RuntimeError("GroupTable is not fitted; call fit() or from_state()")

    def modelled(self, rows: GroupRows) -> np.ndarray:
        """Mask [n_groups]: the groups R6 covers, which is the groups of two."""
        return np.isin(rows.size, self.config.sizes)

    def log_prob(self, rows: GroupRows) -> np.ndarray:
        """Natural-log probability of each group's whole tuple, [n_groups].

        A group of a size R6 does not model is **not scored**: it gets nan, not a
        fallback probability, so it cannot quietly enter an average.  A group of a
        modelled size holding a pair that is not in the outcome vocabulary gets
        -inf, as the node-wise table refuses such a node.
        """
        self._check_fitted()
        out = np.where(self.modelled(rows), -np.inf, np.nan)
        for k in self.config.sizes:
            which = rows.of_size(k)
            usable = (rows.outcome[which, :k] >= 0).all(1)
            which = which[usable]
            if not len(which):
                continue
            table = self.tables.get(k)
            if table is None:                  # the size is modelled but never occurred in fitting
                continue
            base = self._base(rows, which, k)
            codes = self.groups.encode(k, rows.outcome[which, :k])
            out[which] = np.log(table.prob(self.context_ids(rows, which, k), codes, base))
        return out

    def bits(self, rows: GroupRows) -> np.ndarray:
        """Bits to encode each group's tuple, [n_groups]."""
        return -self.log_prob(rows) / np.log(2)

    def nodes(self, rows: GroupRows) -> np.ndarray:
        """Mask over ``rows.member``: the nodes R6 scores, for scoring R1-R5 on the same ones."""
        covered = np.zeros(rows.member.shape, dtype=bool)
        for k in self.config.sizes:
            covered[rows.of_size(k), :k] = True
        return covered

    def bits_per_node(self, rows: GroupRows) -> float:
        """Bits per node, over the nodes R6 covers and no others.

        R6 predicts groups and R1-R5 predict nodes, so a comparison needs a
        convention; this is the obvious one.  Since R6 only models groups of two,
        the denominator is the nodes in groups of two -- the comparison against
        R1-R5 has to be restricted to exactly those nodes, which :meth:`nodes`
        gives as a mask.
        """
        covered = self.modelled(rows)
        return float(self.bits(rows)[covered].sum() / (rows.size[covered].sum()))

    # ── sampling ─────────────────────────────────────────────────────────────
    def sample(self, rows: GroupRows, rng: np.random.Generator) -> np.ndarray:
        """One tuple per group, as value codes [n_groups, max_k], -1 past a group's size.

        The alphabet carries most of the mass but not all of it; a draw that lands
        in the rest gets the k children drawn independently from the marginal,
        which is exactly what the base says that mass is.
        """
        self._check_fitted()
        pairs = self.vocabulary.pairs
        out = np.full(rows.member.shape, -1, dtype=np.int64)
        for k in self.config.sizes:            # a group of another size is left at -1
            which = rows.of_size(k)
            if not len(which):
                continue
            table = self.tables.get(k)
            if table is not None and table.n_tuples:
                alphabet = self.groups.decode(k, np.arange(table.n_tuples))
                base = np.prod(self.marginal[alphabet], axis=1)
                probs = table.probs_over_alphabet(self.context_ids(rows, which, k), base)
                seen = probs.sum(1)
                u = rng.random(len(which))
                codes = draw(probs, rng)
                tuples = alphabet[codes]
                fallback = u >= seen           # the mass the alphabet does not carry
            else:
                tuples = np.zeros((len(which), k), dtype=np.int64)
                fallback = np.ones(len(which), dtype=bool)
            if fallback.any():
                independent = draw(np.tile(self.marginal, (int(fallback.sum()) * k, 1)), rng)
                tuples[fallback] = independent.reshape(-1, k)
            out[which, :k] = pairs[tuples]
        return out

    # ── checkpoints ──────────────────────────────────────────────────────────
    def state(self) -> dict:
        self._check_fitted()
        return {"model": self.name,
                "vocabulary": self.vocabulary.state(),
                "context": asdict(self.encoder.config),
                "groups": self.groups.state(),
                "group_config": asdict(self.config),
                "marginal": self.marginal.tolist(),
                "tables": {str(k): table.state() for k, table in self.tables.items()}}

    @classmethod
    def from_state(cls, state: dict) -> "GroupTable":
        vocabulary = OutcomeVocabulary.from_state(state["vocabulary"])
        context = dict(state["context"])
        context["subtree_edges"] = tuple(context["subtree_edges"])
        encoder = ContextEncoder(vocabulary, ContextConfig(**context))
        group_config = dict(state["group_config"])
        group_config["sizes"] = tuple(group_config["sizes"])
        model = cls(encoder, GroupVocabulary.from_state(state["groups"]),
                    GroupConfig(**group_config))
        model.marginal = np.array(state["marginal"])
        model.tables = {int(k): _GroupBackoff.from_state(s) for k, s in state["tables"].items()}
        return model
