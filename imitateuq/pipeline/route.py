"""Route judge calls under a budget (paper Sections 3.3 and 4.6, Appendix "Routing Judge Calls").

For every dataset and probe seed, the calibrators of ImitateUQ and ImitateUQ + Judge are fit on the validation split.
A share of the test responses then receives the judge call and is scored by ImitateUQ + Judge; the others keep the
judge-free score of ImitateUQ. Three orders decide which responses are called first:

  eig         largest expected information gain (``imitateuq.routing``)
  confidence  least confident judge-free score
  random      a random order

Writes AUROC and log-loss per budget, averaged over the probe seeds, to ``results/<backbone>/routing.json``. Needs
the same artifacts as ``pipeline.evaluate`` (predictions of the runs ``jip`` and ``saplma`` and the judge's verdicts).

Example:
    python -m imitateuq.pipeline.route --backbone llama
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from imitateuq import metrics as M
from imitateuq.artifacts import feature_info, gen_path, results_dir
from imitateuq.chain_features import EVIDENCE_COLUMNS
from imitateuq.config import PROBE_SEEDS
from imitateuq.evaluation import Cell, final_calibrator, final_evidence, load_preds
from imitateuq.registry import BACKBONES, DATASETS, FINAL_PROBE, VERDICT_EDGES
from imitateuq.routing import call_mask, expected_information_gain, imitation_distribution, level_judge_outputs, level_predictions, verdict_levels

BUDGETS = tuple(round(0.1 * k, 1) for k in range(11))


def route_seed(cell: Cell, seed: int, budgets):
    """{metric: {order: [value per budget]}} of one probe seed, or None if its predictions are missing."""
    ev = final_evidence(cell, cell.backbone, seed)
    if ev is None:
        return None
    y_val, y_test = cell.labels("validation"), cell.labels(cell.split)
    (A_val, A_test), (B_val, B_test) = ev.matrices("A"), ev.matrices("B")
    free = final_calibrator(ev, "A")().fit(ev.sv, A_val, y_val)
    with_judge = final_calibrator(ev, "B")().fit(ev.sv, B_val, y_val)
    p_free, p_judge = free.predict(ev.st, A_test), with_judge.predict(ev.st, B_test)

    # Expected information gain: q(l | h) of the verdict head, and p(y | a, l) with J set to its validation mean at level l.
    preds = load_preds(FINAL_PROBE, cell.backbone, seed, cell.dataset, cell.split)
    q = imitation_distribution(np.asarray([preds[s.uid]["verdict_logq"] for s in cell.test]))
    outputs = level_judge_outputs(ev.jv, verdict_levels(ev.jv[:, 0]), len(VERDICT_EDGES) + 1)
    n_u = len(EVIDENCE_COLUMNS)  # the judge output J follows u_base and u_gap in the evidence of ImitateUQ + Judge
    p_levels = level_predictions(lambda X: with_judge.predict(ev.st, X), B_test, (n_u, n_u + 1), outputs)
    eig, _ = expected_information_gain(q, p_levels)

    orders = {"eig": np.argsort(-eig), "confidence": np.argsort(np.abs(p_free - 0.5)), "random": np.random.default_rng(seed).permutation(len(y_test))}
    out = {"auroc": {}, "nll": {}}
    for name, order in orders.items():
        routed = [np.where(call_mask(order, b), p_judge, p_free) for b in budgets]
        out["auroc"][name] = [M.auroc(y_test, p) for p in routed]
        out["nll"][name] = [M.nll(y_test, p) for p in routed]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--seeds", default="all")
    p.add_argument("--budgets", default=",".join(map(str, BUDGETS)), help="shares of the responses that receive a judge call")
    args = p.parse_args()
    budgets = [float(b) for b in args.budgets.split(",")]
    seeds = PROBE_SEEDS if args.seeds == "all" else [int(s) for s in args.seeds.split(",")]
    hidden = feature_info(args.backbone)["hidden_size"]
    res = {"backbone": args.backbone, "budgets": budgets, "datasets": {}}
    for ds in args.datasets.split(","):
        if not gen_path(args.backbone, ds, "test").exists():
            continue
        cell = Cell(args.backbone, ds, "test", hidden)
        rows = [r for r in (route_seed(cell, seed, budgets) for seed in seeds) if r is not None]
        if not rows:
            continue
        mean = {m: {o: np.mean([r[m][o] for r in rows], 0).tolist() for o in rows[0][m]} for m in rows[0]}
        res["datasets"][ds] = {"n_test": len(cell.test), "n_seeds": len(rows), **mean}
        for metric, by_order in mean.items():
            for order, values in by_order.items():
                print(f"[route] {args.backbone} {ds} {metric:5s} {order:10s}", " ".join(f"{v:.3f}" for v in values), flush=True)
    out = results_dir() / args.backbone / "routing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
