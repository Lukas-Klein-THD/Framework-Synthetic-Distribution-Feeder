"""
Sibling groups: the unit the joint reference model R6 works on.

R1-R5 answer for one node at a time.  R6 answers for one *sibling group*: every
child of one parent at once, in the order the sampler draws them (largest
subtree first, ties broken at random by :class:`TreeStructure`).  Its outcome is
a tuple of k node outcomes rather than a single one.

Two facts make that tractable, both measured on the training split:

* groups are small.  51 % of non-root nodes are only children, 87 % sit in a
  group of at most two and 98 % in a group of at most three.
* the collapse that gives 28 observed (ampacity, phase) pairs out of 119 happens
  again on tuples.  Of the 784 outcome pairs two siblings could take, **230**
  occur; of the 21 952 triples, **572**; of the 614 656 quadruples, 398.

:class:`GroupVocabulary` is that alphabet, one per group size, fitted on the
training split exactly as :class:`OutcomeVocabulary` is and stored with the
checkpoint, so scoring and generation encode as training did.

The root of a feeder is in no sibling group, so R6 models every node except the
roots: 244 348 of the 246 272 training nodes.  A comparison with R1-R5 in bits
per node has to leave the roots out on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plugins.conditional.encoding import ContextEncoder, TreeStructure
from gridgen.core.feeder import Feeder


@dataclass(frozen=True)
class GroupRows:
    """Every sibling group of a batch of trees, one row per group.

    All arrays have G rows, in the order the groups were found (by tree, then by
    parent node).  The per-member arrays are [G, max_k] and padded with -1 past a
    group's own size, so one array covers groups of different sizes.

    feeder        [G]          which tree of the batch the group is in
    parent        [G]          the parent node's index in that tree
    size          [G]          k, how many children the parent has
    member        [G, max_k]   the children's node indices, in rank order
    parent_code   [G]          the parent's value code (ampacity class * 7 + phase)
    subtree_bin   [G, max_k]   each child's subtree-size bin
    outcome       [G, max_k]   each child's outcome, -1 for a pair not in the vocabulary
    """

    feeder: np.ndarray
    parent: np.ndarray
    size: np.ndarray
    member: np.ndarray
    parent_code: np.ndarray
    subtree_bin: np.ndarray
    outcome: np.ndarray

    def __len__(self) -> int:
        return len(self.size)

    @property
    def n_nodes(self) -> int:
        """How many nodes the groups cover: every node of the batch but the roots."""
        return int(self.size.sum())

    def of_size(self, k: int) -> np.ndarray:
        """Row positions of the groups with exactly k children."""
        return np.nonzero(self.size == k)[0]


def group_rows(tree: TreeStructure, value_code: np.ndarray, outcome: np.ndarray) -> GroupRows:
    """The sibling groups of ``tree``, with the values generated so far.

    ``value_code`` and ``outcome`` are [B, M] as everywhere else; only the parents'
    value codes and the members' outcomes are read, so a half-generated tree is
    fine as long as every group parent already has a value.
    """
    parents_b, parents_j = np.nonzero(tree.out_degree > 0)       # the nodes that have children
    n_groups = len(parents_b)
    position = np.full(tree.parent.shape, -1, dtype=np.int64)    # (tree, node) -> group row
    position[parents_b, parents_j] = np.arange(n_groups)

    child_b, child_j = np.nonzero(tree.parent >= 0)              # every non-root node
    row = position[child_b, tree.parent[child_b, child_j]]
    rank = tree.rank[child_b, child_j]

    max_k = int(tree.out_degree[parents_b, parents_j].max()) if n_groups else 0
    member = np.full((n_groups, max_k), -1, dtype=np.int64)
    member[row, rank] = child_j                                  # rank order, by construction

    present = member >= 0
    safe = np.maximum(member, 0)
    in_tree = parents_b[:, None]
    return GroupRows(
        feeder=parents_b,
        parent=parents_j,
        size=present.sum(1),
        member=member,
        parent_code=value_code[parents_b, parents_j],
        subtree_bin=np.where(present, tree.subtree_bin[in_tree, safe], -1),
        outcome=np.where(present, outcome[in_tree, safe], -1),
    )


def group_feeders(encoder: ContextEncoder, feeders: list[Feeder],
                  rng: np.random.Generator) -> GroupRows:
    """The sibling groups of real feeders, with their true values (for fitting and scoring).

    The counterpart of :meth:`ContextEncoder.encode_feeders`, and it uses the same
    encoder, so the subtree bins and the sibling order are the ones R1-R5 see.
    ``rng`` only breaks ties between equal-sized siblings; seed 0 by convention.
    """
    voc = encoder.vocabulary
    tree = encoder.structure([np.asarray(f.adjacency) for f in feeders], rng)
    code = np.stack([voc.value_code(f.attributes["ampacity"], f.attributes["phase"])
                     for f in feeders])
    return group_rows(tree, code, voc.outcome_of_code(code))


class GroupVocabulary:
    """The outcome tuples that occur, one alphabet per group size.

    A tuple is stored as a single integer in base ``n_outcomes`` (28), most
    significant digit first, which is unique for k <= 13 and lets encoding be a
    ``searchsorted`` over sorted keys.  ``encode`` returns -1 for a tuple that does
    not occur in training; that is not a failure, and :class:`GroupTable` scores
    such a tuple through its independent base distribution.
    """

    def __init__(self, n_outcomes: int = 0, keys: dict[int, np.ndarray] | None = None):
        self.n_outcomes = n_outcomes
        #: group size -> sorted [n_tuples] integer keys of the tuples seen in training
        self.keys = dict(keys or {})

    # ── fitting ──────────────────────────────────────────────────────────────
    def fit(self, rows: GroupRows, n_outcomes: int) -> "GroupVocabulary":
        """Collect the distinct tuples per group size.  Groups holding a pair that is
        not in the outcome vocabulary are skipped: they have no tuple to collect."""
        self.n_outcomes = n_outcomes
        self.keys = {}
        for k in sorted(set(int(k) for k in rows.size)):
            tuples = rows.outcome[rows.of_size(k), :k]
            tuples = tuples[(tuples >= 0).all(1)]
            if len(tuples):
                self.keys[k] = np.unique(self.key(tuples))
        return self

    # ── the alphabet ─────────────────────────────────────────────────────────
    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self.keys))

    def n_tuples(self, k: int) -> int:
        return len(self.keys.get(k, ()))

    def key(self, tuples: np.ndarray) -> np.ndarray:
        """[n, k] outcomes -> [n] integer keys, base n_outcomes, most significant first."""
        tuples = np.atleast_2d(np.asarray(tuples, dtype=np.int64))
        key = np.zeros(len(tuples), dtype=np.int64)
        for column in range(tuples.shape[1]):
            key = key * self.n_outcomes + tuples[:, column]
        return key

    def encode(self, k: int, tuples: np.ndarray) -> np.ndarray:
        """[n, k] outcomes -> [n] codes in 0..n_tuples(k)-1, or -1 if never seen."""
        known = self.keys.get(k)
        if known is None or not len(known):
            return np.full(len(np.atleast_2d(tuples)), -1, dtype=np.int64)
        wanted = self.key(tuples)
        position = np.clip(np.searchsorted(known, wanted), 0, len(known) - 1)
        return np.where(known[position] == wanted, position, -1)

    def decode(self, k: int, codes: np.ndarray) -> np.ndarray:
        """[n] codes -> [n, k] outcomes."""
        key = self.keys[k][np.asarray(codes, dtype=np.int64)]
        out = np.empty((len(key), k), dtype=np.int64)
        for column in range(k - 1, -1, -1):
            out[:, column] = key % self.n_outcomes
            key = key // self.n_outcomes
        return out

    # ── checkpoints ──────────────────────────────────────────────────────────
    def state(self) -> dict:
        """Plain Python types, so ``torch.load(weights_only=True)`` accepts it."""
        return {"n_outcomes": self.n_outcomes,
                "keys": {str(k): keys.tolist() for k, keys in self.keys.items()}}

    @classmethod
    def from_state(cls, state: dict) -> "GroupVocabulary":
        return cls(state["n_outcomes"],
                   {int(k): np.array(keys, dtype=np.int64) for k, keys in state["keys"].items()})
