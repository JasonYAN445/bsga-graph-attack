"""Baselines not provided as targeted attacks by DeepRobust."""

import numpy as np
import scipy.sparse as sp


def targeted_dice(adj, labels, target, n_flips, rng):
    """DICE (Disconnect Internally, Connect Externally) around one target node.

    Alternates between removing an edge from the target to a same-label
    neighbour and adding an edge from the target to a node of another label.
    """
    adj = adj.tolil(copy=True)
    n = adj.shape[0]
    for step in range(n_flips):
        neigh = np.array(adj.rows[target])
        same = neigh[labels[neigh] == labels[target]] if len(neigh) else neigh
        if step % 2 == 0 and len(same) > 0:
            j = rng.choice(same)
            adj[target, j] = adj[j, target] = 0
        else:
            candidates = np.where(labels != labels[target])[0]
            candidates = np.setdiff1d(candidates, neigh)
            if len(candidates) == 0:
                continue
            j = rng.choice(candidates)
            adj[target, j] = adj[j, target] = 1
    return sp.csr_matrix(adj)
