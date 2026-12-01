# BSGA: Beam-Search Gradient Attack on Graph Neural Networks

A targeted structure attack on graph convolutional networks (GCNs). BSGA makes a
target node misclassified by changing a few of its edges, and keeps the total
number of edges unchanged so the perturbation is harder to notice.

This repository is a clean **2026 re-implementation** of the method from my
undergraduate thesis at Fudan University (2021, advised by Prof. Jie Ding).
The original experiment code was lost, so the method was rewritten from the
algorithm described in the thesis and all experiments were rerun.

## Method

FGA ([Chen et al., 2018](https://arxiv.org/abs/1809.02797)) attacks greedily: at
each step it flips the single edge with the largest gradient of the target's
loss. BSGA adds a small beam search with one-step lookahead. Each step applies
one **paired perturbation**, an edge addition followed by an edge removal:

1. Compute the gradient of the target node's loss with respect to the adjacency
   matrix and symmetrize it.
2. Take the `T` absent edges at the target with the largest positive gradient as
   candidate additions (the beam).
3. For each candidate, add it, recompute the gradient on the modified graph, and
   pair it with the existing edge whose removal increases the loss most.
4. Evaluate the loss of all `T` (add, remove) pairs and apply the best one.

Because every step adds one edge and removes one, the edge count never changes.
The implementation is in [`bsga/attack.py`](bsga/attack.py).

## Experimental setup

* **Victim model:** 2-layer GCN (16 hidden units) from
  [DeepRobust](https://github.com/DSE-MSU/DeepRobust), on the largest connected
  component of each dataset (Nettack setting).
* **Targets:** 160 correctly classified test nodes per dataset, chosen as in the
  Nettack paper: 25% with the highest classification margin, 25% with the
  lowest, and 50% at random.
* **Budget:** each method gets `2 * s` edge flips on a target, with
  `s = min(max(1, degree // 2), 20)`. BSGA spends them as `s` paired steps. The
  cap of 20 steps keeps runtime manageable on high-degree nodes; the thesis used
  `degree // 2` without a cap.
* **Settings:** *evasion* (victim trained on the clean graph, tested on the
  attacked graph) and *poisoning* (victim retrained on the attacked graph).
* **Baselines:** FGA, Nettack ([Zügner et al., KDD 2018](https://arxiv.org/abs/1805.07984)),
  random edge additions (RND), and a targeted DICE.
* Beam width `T = 5`, seed 15, CPU only.

## Results

**Evasion** (attack success rate, higher is better)

| Dataset | BSGA | FGA | Nettack | RND | DICE |
|---|---|---|---|---|---|
| Cora | 67.5% | 62.5% | **76.9%** | 36.9% | 39.4% |
| Cora-ML | 79.4% | 75.6% | **82.5%** | 31.9% | 34.4% |
| Citeseer | 53.1% | 51.9% | **74.4%** | 35.6% | 36.9% |

**Poisoning** (attack success rate, higher is better)

| Dataset | BSGA | FGA | Nettack | RND | DICE |
|---|---|---|---|---|---|
| Cora | 73.1% | 73.1% | **87.5%** | 45.6% | 35.6% |
| Cora-ML | 80.6% | 79.4% | **90.0%** | 46.2% | 38.1% |
| Citeseer | 71.9% | 64.4% | **85.0%** | 47.5% | 40.0% |

**Attack time per target** (seconds, CPU)

| Dataset | BSGA | FGA | Nettack | RND | DICE |
|---|---|---|---|---|---|
| Cora | 1.30 | 9.64 | 1.21 | 0.02 | 0.00 |
| Cora-ML | 2.96 | 24.15 | 5.47 | 0.06 | 0.01 |
| Citeseer | 0.97 | 6.09 | 0.94 | 0.03 | 0.00 |

Targets per dataset: Cora 160 (3 capped), Cora-ML 160 (9 capped), Citeseer 160 (2 capped)

## Discussion

* **BSGA matches or beats FGA**, the greedy gradient attack it extends, in all six
  comparisons (five wins, one tie on Cora poisoning), by 1.2 to 7.5 points. The
  lookahead avoids some short-sighted greedy choices.
* **Nettack is stronger than both.** Nettack scores every candidate flip exactly
  on a linearized GCN, whereas FGA and BSGA rely on gradients, which are only a
  local, continuous approximation of the effect of flipping a binary edge. BSGA
  scores only `T` candidates exactly, which narrows but does not close the gap.
  BSGA also restricts itself to edge-count-preserving pairs; Nettack does not.
* **Correction to the thesis.** The thesis reported BSGA well above Nettack
  (e.g. 92% vs. 65% on Cora). That comparison could not be reproduced. The most
  likely cause is a difference in the Nettack setup or the budget, which cannot
  be checked because the original code is lost. The numbers above are the ones I
  stand behind.
* Implementation note: `bsga/attack.py` normalizes the adjacency matrix with
  O(n²) broadcasting instead of DeepRobust's dense diagonal products (O(n³)),
  which accounts for part of BSGA's speed advantage over DeepRobust's FGA.

## Usage

```bash
conda create -n bsga python=3.10
conda activate bsga
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
pip install deeprobust==0.2.11 torch_geometric "numpy<2" tqdm

python experiments/run_targeted.py --dataset cora --n_targets 160
python experiments/summarize.py
```

Datasets are downloaded automatically by DeepRobust into `data/`. Results are
written to `results/<dataset>_T<beam>_seed<seed>.json`.

```python
from bsga import BSGA

attack = BSGA(surrogate_gcn, beam_width=5)
modified_adj = attack.attack(features, adj, labels, idx_train, target_node, n_steps=3)
```

## Reference

Haojie Yan. *Adversarial Attacks on Graph Neural Networks Based on Beam Search
and Gradients.* Undergraduate thesis, Fudan University, 2021 (in Chinese).

## License

MIT
