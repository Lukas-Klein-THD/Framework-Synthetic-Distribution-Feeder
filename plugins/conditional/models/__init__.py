"""
The conditional models, and loading any of them from a checkpoint.

Every checkpoint names its class in ``state["model"]``, so whoever loads one
does not need to know which model is inside.
"""

from __future__ import annotations

import torch

from plugins.conditional.models.base import ConditionalModel
from plugins.conditional.models.group import GroupTable
from plugins.conditional.models.mlp import MLPModel
from plugins.conditional.models.qcbm import QCBMModel
from plugins.conditional.models.table import BackoffTable

#: ``name`` -> class, for every model that rebuilds itself from a checkpoint; a new
#: model adds itself here.  GroupTable (R6) is in it too, although its unit is a
#: sibling group rather than a node, so that one loader serves every checkpoint.
MODELS: dict[str, type] = {BackoffTable.name: BackoffTable,
                           MLPModel.name: MLPModel,
                           QCBMModel.name: QCBMModel,
                           GroupTable.name: GroupTable}

__all__ = ["ConditionalModel", "BackoffTable", "MLPModel", "QCBMModel", "GroupTable",
           "MODELS", "load_model"]


def load_model(path: str):
    """Rebuild a fitted model from a checkpoint; ``state["model"]`` says which class."""
    state = torch.load(path, weights_only=True)
    if state.get("model") not in MODELS:
        raise ValueError(f"unknown model {state.get('model')!r} in {path}; "
                         f"known: {sorted(MODELS)}")
    return MODELS[state["model"]].from_state(state)
