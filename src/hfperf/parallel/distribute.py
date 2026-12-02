"""Static distribution of the unique pair rows ij among P workers.

Row ij of the unique-quartet triangle holds ij + 1 quartets (all kl <= ij), so the
rows have very different costs: row 0 has 1 quartet, the last row npair of them.

    block     contiguous, equal NUMBER of rows   -> the last worker gets ~2x the mean work
    cyclic    round robin  r = rank, rank+P, ... -> balanced to within one row
    weighted  contiguous, equal estimated quartet COUNT (sum of ij+1) per worker
              -> balanced in counts, but NOT in time: contiguous blocks group pairs of the
              same angular momentum, and a (dd|dd) quartet costs far more than an (ss|ss)
    lpt       "longest processing time first" greedy assignment with a per-row cost model
              (needs `costs`, see pair_cost_model): rows sorted by cost, each one given to the
              currently least-loaded worker.  Static, deterministic (every rank computes the
              same assignment), and balanced in estimated TIME.
"""
from __future__ import annotations

import heapq

import numpy as np

SCHEMES = ("block", "cyclic", "weighted", "lpt")


def row_costs(npair: int) -> np.ndarray:
    """Estimated cost of each row = number of quartets in it (ignores screening and l)."""
    return np.arange(1, npair + 1, dtype=np.int64)


def pair_cost_model(lmn, offsets) -> np.ndarray:
    """Estimated cost of every unique pair row ij (ordering i >= j, ij = i(i+1)/2 + j).

    A pair (ij) carries w_ij = (#primitive pairs) x (#Hermite terms (Lx+1)(Ly+1)(Lz+1));
    a quartet costs ~ w_ij * w_kl, so row ij costs ~ w_ij * sum_{kl <= ij} w_kl.
    Screening is ignored; only the relative costs matter."""
    lmn = np.asarray(lmn).reshape(-1, 3)
    nprim = np.diff(np.asarray(offsets))
    n = len(nprim)
    ii, jj = np.tril_indices(n)                 # row-major lower triangle = ij order
    order = np.lexsort((jj, ii))
    ii, jj = ii[order], jj[order]
    L = lmn[ii] + lmn[jj]
    w = (nprim[ii] * nprim[jj] * np.prod(L + 1, axis=1)).astype(float)
    return w * np.cumsum(w)


def lpt_assign(costs, nworkers: int) -> np.ndarray:
    """owner[ij] for the greedy longest-processing-time-first schedule."""
    costs = np.asarray(costs, float)
    owner = np.empty(len(costs), dtype=np.int64)
    heap = [(0.0, r) for r in range(nworkers)]
    for ij in np.argsort(-costs, kind="stable"):
        load, r = heapq.heappop(heap)
        owner[ij] = r
        heapq.heappush(heap, (load + costs[ij], r))
    return owner


def distribute(npair: int, nworkers: int, rank: int, scheme: str = "cyclic", costs=None) -> np.ndarray:
    """Pair-row indices (int64, ascending) owned by `rank` out of `nworkers`."""
    if not 0 <= rank < nworkers:
        raise ValueError("need 0 <= rank < nworkers")
    if scheme == "lpt":
        if costs is None or len(costs) != npair:
            raise ValueError("scheme 'lpt' needs costs (one per pair row), e.g. pair_cost_model(lmn, offsets)")
        return np.flatnonzero(lpt_assign(costs, nworkers) == rank).astype(np.int64)
    if scheme == "cyclic":
        return np.arange(rank, npair, nworkers, dtype=np.int64)
    if scheme == "block":
        edges = np.linspace(0, npair, nworkers + 1).round().astype(np.int64)
    elif scheme == "weighted":
        cum = np.concatenate([[0], np.cumsum(row_costs(npair))])
        targets = np.linspace(0, cum[-1], nworkers + 1)
        edges = np.searchsorted(cum, targets).astype(np.int64)
        edges[0], edges[-1] = 0, npair
    else:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    return np.arange(edges[rank], edges[rank + 1], dtype=np.int64)


def imbalance(npair: int, nworkers: int, scheme: str, costs=None) -> float:
    """max/mean of the estimated cost per worker (1.0 = perfect balance).
    costs=None: quartet counts (ij + 1); otherwise e.g. pair_cost_model(...)."""
    c = row_costs(npair) if costs is None else np.asarray(costs, float)
    loads = np.array([c[distribute(npair, nworkers, r, scheme, costs)].sum() for r in range(nworkers)], float)
    return float(loads.max() / loads.mean())
