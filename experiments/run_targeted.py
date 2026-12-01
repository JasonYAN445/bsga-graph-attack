"""Compare BSGA with baseline targeted attacks on a GCN.

Protocol (following the 2021 thesis and the Nettack paper):
  * Targets: correctly classified test nodes; 25% with the highest classification
    margin, 25% with the lowest, 50% chosen at random.
  * Budget: every method gets 2 * s edge flips on a target, where
    s = min(max(1, degree // 2), max_steps); BSGA spends them as s paired
    add/remove steps. The cap (default 20) keeps runtime manageable on
    high-degree nodes; the thesis used degree // 2 without a cap.
  * Success: the victim GCN misclassifies the target.
      - evasion:   victim trained on the clean graph, evaluated on the attacked graph
      - poisoning: victim retrained on the attacked graph

Usage:
  python experiments/run_targeted.py --dataset cora --n_targets 160 --setting both
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from deeprobust.graph.data import Dataset
from deeprobust.graph.defense import GCN
from deeprobust.graph.targeted_attack import FGA, Nettack, RND
from deeprobust.graph.utils import classification_margin
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsga import BSGA, targeted_dice  # noqa: E402

METHODS = ["BSGA", "FGA", "Nettack", "RND", "DICE"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cora", choices=["cora", "cora_ml", "citeseer", "polblogs"])
    p.add_argument("--n_targets", type=int, default=160)
    p.add_argument("--beam_width", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=20,
                   help="cap on paired steps per target (budget = 2 * steps flips)")
    p.add_argument("--setting", default="both", choices=["evasion", "poisoning", "both"])
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default="results")
    return p.parse_args()


def train_gcn(features, adj, labels, idx_train, idx_val, device, relu=True, dropout=0.5):
    model = GCN(nfeat=features.shape[1], nhid=16, nclass=int(labels.max()) + 1,
                dropout=dropout, with_relu=relu, with_bias=relu, device=device).to(device)
    model.fit(features, adj, labels, idx_train, idx_val, patience=30)
    model.eval()
    return model


def select_targets(model, labels, idx_test, n_targets, rng):
    output = model.predict()
    margins = {}
    for idx in idx_test:
        m = classification_margin(output[idx], labels[idx])
        if m > 0:
            margins[int(idx)] = m
    ranked = [k for k, _ in sorted(margins.items(), key=lambda x: x[1], reverse=True)]
    q = n_targets // 4
    high, low, rest = ranked[:q], ranked[-q:], ranked[q:-q]
    others = rng.choice(rest, n_targets - 2 * q, replace=False).tolist()
    return high + low + others


def misclassified(model, features, adj, labels, target):
    output = model.predict(features, adj)
    return int(output.argmax(1)[target].item() != labels[target])


def main():
    args = parse_args()
    methods = args.methods.split(",")
    settings = ["evasion", "poisoning"] if args.setting == "both" else [args.setting]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.data_root, exist_ok=True)
    data = Dataset(root=args.data_root, name=args.dataset, setting="nettack", seed=args.seed)
    adj, features, labels = data.adj, data.features, data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    degrees = adj.sum(0).A1

    # Gradient surrogate (FGA, BSGA), linearized surrogate (Nettack), clean victim (evasion).
    surrogate = train_gcn(features, adj, labels, idx_train, idx_val, device, relu=True, dropout=0.0)
    lin_surrogate = train_gcn(features, adj, labels, idx_train, idx_val, device, relu=False, dropout=0.0)
    victim = train_gcn(features, adj, labels, idx_train, idx_val, device)

    targets = select_targets(victim, labels, idx_test, args.n_targets, rng)
    hits = {s: {m: 0 for m in methods} for s in settings}
    runtime = {m: 0.0 for m in methods}
    n_capped = 0

    for target in tqdm(targets, desc=args.dataset):
        steps = min(max(1, int(degrees[target]) // 2), args.max_steps)
        n_capped += int(max(1, int(degrees[target]) // 2) > args.max_steps)
        n_flips = 2 * steps
        for m in methods:
            t0 = time.time()
            if m == "BSGA":
                atk = BSGA(surrogate, beam_width=args.beam_width, device=device)
                mod = atk.attack(features, adj, labels, idx_train, target, steps)
            elif m == "FGA":
                atk = FGA(surrogate, nnodes=adj.shape[0], device=device).to(device)
                atk.attack(features, adj, labels, idx_train, target, n_flips)
                mod = atk.modified_adj
            elif m == "Nettack":
                atk = Nettack(lin_surrogate, nnodes=adj.shape[0], attack_structure=True,
                              attack_features=False, device=device).to(device)
                atk.attack(features, adj, labels, target, n_flips, direct=True, verbose=False)
                mod = atk.modified_adj
            elif m == "RND":
                atk = RND()
                atk.attack(adj, labels, idx_train, target, n_flips)
                mod = atk.modified_adj
            elif m == "DICE":
                mod = targeted_dice(adj, labels, target, n_flips, rng)
            runtime[m] += time.time() - t0
            mod = mod.tocsr() if hasattr(mod, "tocsr") else mod

            if "evasion" in hits:
                hits["evasion"][m] += misclassified(victim, features, mod, labels, target)
            if "poisoning" in hits:
                poisoned = train_gcn(features, mod, labels, idx_train, idx_val, device)
                hits["poisoning"][m] += misclassified(poisoned, features, mod, labels, target)

    n = len(targets)
    result = {
        "dataset": args.dataset, "n_targets": n, "beam_width": args.beam_width, "seed": args.seed,
        "max_steps": args.max_steps, "n_targets_capped": n_capped,
        "success_rate": {s: {m: hits[s][m] / n for m in methods} for s in settings},
        "attack_seconds_per_target": {m: runtime[m] / n for m in methods},
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.dataset}_T{args.beam_width}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
