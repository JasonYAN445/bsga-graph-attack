"""Beam-Search Gradient Attack (BSGA) on graph convolutional networks.

A targeted structure attack. Each step applies one *paired* perturbation to the
target node's edges: one edge addition followed by one edge removal, so the
total edge count is unchanged.

Step h:
  1. Compute the gradient of the target's loss w.r.t. the adjacency matrix and
     symmetrize it.
  2. Take the T absent target edges with the largest positive gradient as
     candidate additions (the "beam").
  3. For each candidate, add it, recompute the gradient on the modified graph,
     and pair it with the present target edge whose removal increases the loss
     most (most negative gradient). This is the one-step lookahead.
  4. Evaluate the loss after each of the T (add, remove) pairs and apply the
     best pair.

Reference: H. Yan, "Adversarial attacks on graph neural networks based on beam
search and gradients" (undergraduate thesis, Fudan University, 2021).
This file is a clean re-implementation written in 2026.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from deeprobust.graph import utils


class BSGA:
    """Beam-search gradient attack on a trained (surrogate) GCN.

    Parameters
    ----------
    surrogate : deeprobust.graph.defense.GCN
        Trained model used to compute gradients.
    beam_width : int
        Number of candidate edge additions examined per step (T in the thesis).
    device : str
    """

    def __init__(self, surrogate, beam_width=5, device="cpu"):
        self.surrogate = surrogate
        self.beam_width = beam_width
        self.device = device
        self.modified_adj = None

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _normalize(adj):
        """D^{-1/2} (A + I) D^{-1/2}, computed with O(n^2) broadcasting.

        Same result as deeprobust.graph.utils.normalize_adj_tensor, which uses
        dense diagonal-matrix products and costs O(n^3).
        """
        a = adj + torch.eye(adj.shape[0], device=adj.device)
        d = a.sum(1).pow(-0.5)
        d[torch.isinf(d)] = 0.0
        return a * d[:, None] * d[None, :]

    def _target_loss(self, adj, features, target, label):
        output = self.surrogate(features, self._normalize(adj))
        return F.nll_loss(output[[target]], label)

    def _target_grad(self, adj, features, target, label):
        """Symmetrized gradient of the target loss w.r.t. the target's row."""
        adj = adj.detach().requires_grad_(True)
        loss = self._target_loss(adj, features, target, label)
        grad = torch.autograd.grad(loss, adj)[0]
        return grad[target] + grad[:, target]

    @staticmethod
    def _flip(adj, i, j):
        adj = adj.clone()
        value = 1.0 - adj[i, j]
        adj[i, j] = value
        adj[j, i] = value
        return adj

    # ----------------------------------------------------------------- attack
    def attack(self, features, adj, labels, idx_train, target, n_steps):
        """Run ``n_steps`` paired (add, remove) perturbations on ``target``.

        Each step flips two edges, so the total budget is ``2 * n_steps`` flips.
        """
        self.surrogate.eval()
        adj_t = torch.FloatTensor(np.asarray(adj.todense())).to(self.device)
        feat_t = utils.sparse_mx_to_torch_sparse_tensor(features).to(self.device) \
            if sp.issparse(features) else torch.FloatTensor(features).to(self.device)

        # Pseudo-label: true label on training nodes, surrogate prediction elsewhere.
        with torch.no_grad():
            pseudo = self.surrogate.predict().argmax(1)
        pseudo[idx_train] = torch.LongTensor(labels[idx_train]).to(self.device)
        label = pseudo[[target]]

        n = adj_t.shape[0]
        for _ in range(n_steps):
            row = adj_t[target]

            # (1)-(2) candidate additions: absent edges with positive gradient.
            g = self._target_grad(adj_t, feat_t, target, label)
            add_score = g.clone()
            add_score[row > 0] = -np.inf
            add_score[target] = -np.inf
            k = min(self.beam_width, int(torch.isfinite(add_score).sum()))
            if k == 0:
                break
            candidates = torch.topk(add_score, k).indices.tolist()

            # (3)-(4) one-step lookahead: pair each addition with the best removal.
            best = None
            for j in candidates:
                adj_add = self._flip(adj_t, target, j)
                g2 = self._target_grad(adj_add, feat_t, target, label)
                rm_score = g2.clone()
                rm_score[adj_add[target] == 0] = np.inf
                rm_score[j] = np.inf          # do not undo the edge just added
                if not torch.isfinite(rm_score).any():
                    continue
                l = int(torch.argmin(rm_score))
                adj_pair = self._flip(adj_add, target, l)
                with torch.no_grad():
                    loss = self._target_loss(adj_pair, feat_t, target, label).item()
                if best is None or loss > best[0]:
                    best = (loss, j, l)

            if best is None:
                break
            _, j, l = best
            adj_t = self._flip(self._flip(adj_t, target, j), target, l)

        self.modified_adj = sp.csr_matrix(adj_t.detach().cpu().numpy())
        return self.modified_adj
