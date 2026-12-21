"""
Train the reference models on the same data.

    python examples/train.py --model staged --device cuda
    python examples/train.py --model feedergan-improved --device cuda
    python examples/train.py --model conditional-table            # all six ladder rungs
    python examples/train.py --model conditional-mlp --rung R5    # the network, R5 context
    python examples/train.py --model conditional-qcbm --encoding index

All models read the same source: every feeder and sub-feeder with at least
M = 128 nodes, truncated to its first 128 BFS nodes.  Checkpoints go to
``checkpoints/<model>/``; the comparison uses the final checkpoint of each.
The conditional tables are fitted by counting, so ``--device`` and
``--iterations`` do not apply to them; ``--rung`` picks one ladder rung.
The conditional MLP trains on the CPU with the context of a rung (R2-R5; R2_control
is the factorised table, which has no network counterpart) and is saved as
``mlp_<rung>.pt`` next to the tables; ``--iterations`` caps its epochs.
The unconditional QCBM learns the outcome distribution of all training nodes
(no context, so ``--rung`` does not apply) and is saved as
``qcbm_<encoding>.pt`` (``qcbm_<encoding>_<entanglement>.pt`` for an
entanglement other than linear); ``--iterations`` sets its optimiser steps.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plugins.distribution import TensorFeederSource      # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        choices=["staged", "feedergan-improved", "conditional-table",
                                 "conditional-mlp", "conditional-qcbm"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=None,
                        help="override the configured iteration count (for smoke tests)")
    parser.add_argument("--out", default=None, help="checkpoint directory")
    parser.add_argument("--split", default="train", choices=["train", "all"],
                        help="train on the training part of the held-out split (default) "
                             "or on every graph")
    parser.add_argument("--stage", default="all", choices=["all", "topology", "attributes"],
                        help="staged model only: train one stage, keep the other's checkpoint")
    parser.add_argument("--rung", default="all",
                        choices=["R1", "R2_control", "R2", "R3", "R4", "R5", "all"],
                        help="conditional models only: one ladder rung, or all "
                             "(the MLP skips R1 and R2_control)")
    parser.add_argument("--encoding", default="index",
                        help="QCBM only: how outcomes sit on the qubits (index, split)")
    parser.add_argument("--entanglement", default="linear",
                        help="QCBM only: function in quantum/entanglement.py choosing the CX pairs")
    parser.add_argument("--loss", default="kl", choices=["kl", "mmd"],
                        help="QCBM only: training loss (kl = cross-entropy in bits, mmd = squared MMD)")
    args = parser.parse_args()
    start = time.time()

    if args.model == "staged":
        from dataclasses import replace
        from plugins.staged import config
        from plugins.staged.training import train_attributes, train_topology

        source = TensorFeederSource(split=None if args.split == "all" else args.split)
        print(source)
        out = args.out or config.CHECKPOINT_DIR
        topo, attr = config.TopologyConfig(), config.AttributeConfig()
        if args.iterations:
            topo = replace(topo, iterations=args.iterations)
            attr = replace(attr, iterations=args.iterations)
        if args.stage in ("all", "topology"):
            train_topology(source, topo, device=args.device, out_dir=out, log_every=500)
        if args.stage in ("all", "attributes"):
            train_attributes(source, attr, device=args.device, out_dir=out, log_every=500)
        print(f"checkpoints: {out}/topology.pt, {out}/attributes.pt")
    elif args.model == "conditional-table":
        from plugins.conditional import config
        from plugins.conditional.training import fit_table

        source = TensorFeederSource(split=None if args.split == "all" else args.split)
        print(source)
        feeders = list(source)                              # read once, fit every rung
        out = args.out or config.CHECKPOINT_DIR
        rungs = list(config.LADDER) if args.rung == "all" else [args.rung]
        for rung in rungs:
            context, table = config.LADDER[rung]
            _, path = fit_table(feeders, context, table, out_dir=out, name=rung)
            print(f"{rung}: {path}")
    elif args.model == "conditional-mlp":
        from dataclasses import replace
        from plugins.conditional import config
        from plugins.conditional.training import fit_mlp

        if args.rung in ("R1", "R2_control"):
            parser.error("R1 has no context and R2_control is the factorised table; "
                         "the MLP takes the context of R2-R5")
        source = TensorFeederSource(split=None if args.split == "all" else args.split)
        print(source)
        feeders = list(source)                              # read once, fit every rung
        out = args.out or config.CHECKPOINT_DIR
        mlp = config.MLPConfig()
        if args.iterations:
            mlp = replace(mlp, max_epochs=args.iterations)
        rungs = ([r for r in config.LADDER if r not in ("R1", "R2_control")]
                 if args.rung == "all" else [args.rung])
        for rung in rungs:
            context, _ = config.LADDER[rung]
            model, path = fit_mlp(feeders, context, mlp, out_dir=out, name=f"mlp_{rung}")
            best = min(model.history, key=lambda epoch: epoch["validation"])
            print(f"{rung}: {path}  (best epoch {best['epoch']} of {len(model.history)}, "
                  f"validation {best['validation']:.4f} bits)")
    elif args.model == "conditional-qcbm":
        from dataclasses import replace
        from plugins.conditional import config
        from plugins.conditional.training import fit_qcbm

        source = TensorFeederSource(split=None if args.split == "all" else args.split)
        print(source)
        out = args.out or config.CHECKPOINT_DIR
        qcbm = replace(config.QCBMConfig(), encoding=args.encoding,
                       entanglement=args.entanglement, loss=args.loss)
        if args.iterations:
            qcbm = replace(qcbm, iterations=args.iterations)
        name = f"qcbm_{args.encoding}"
        if args.entanglement != "linear":                   # linear keeps the short name
            name += f"_{args.entanglement}"
        if args.loss != "kl":                               # kl keeps the short name
            name += f"_{args.loss}"
        model, path = fit_qcbm(source, qcbm, out_dir=out, name=name)
        unit = "bits" if args.loss == "kl" else "(squared MMD)"
        print(f"{path}  ({model.basis_map.n_qubits} qubits, {len(model.theta)} angles, "
              f"{len(model.history)} steps, final loss {model.history[-1]:.4g} {unit}, "
              f"leakage {model.leakage:.4f})")
    elif args.model == "feedergan-improved":
        from dataclasses import replace
        from plugins.feedergan_improved import config
        from plugins.feedergan_improved.training import train

        source = TensorFeederSource(extras=("distance", "pseudo_load", "level"),
                                    split=None if args.split == "all" else args.split)
        print(source)
        tc = config.TrainConfig()
        if args.iterations:
            tc = replace(tc, iterations=args.iterations,
                         checkpoint_interval=min(tc.checkpoint_interval, args.iterations))
        path = train(source, train_cfg=tc, out_dir=args.out, device=args.device)
        print(f"checkpoint: {path}")
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
