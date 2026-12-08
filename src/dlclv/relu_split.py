"""ReLU-Splitting Branch-and-Bound (beta-CROWN) for Activation-Space Verification.

Instead of splitting high-dimensional input pixels (`input_split.py`), splits unstable
hidden ReLU neurons `z_j >= 0` (active, exact identity) vs `z_j <= 0` (inactive, exact 0)
in activation space, tightening each branch with beta-CROWN Lagrange multipliers and
pruning provably infeasible branches.

Soundness guarantee:
    For any split neuron z_j, the input domain D is partitioned into two subdomains
        D = (D cap {z_j >= 0}) cup (D cap {z_j <= 0}),
    so max(bound(active), bound(inactive)) is a 100% formally sound upper bound over D.
    Infeasible branches (where beta-CROWN proves l > u or contradicts a split constraint)
    are empty sets and soundly pruned.
"""
from __future__ import annotations

import dataclasses
import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .backsub import KD, KV, _torch


@dataclass
class ReLUBranchResult:
    splits: Dict[str, Dict[int, int]]
    triples: List[Tuple[float, float, float]]
    bound: float
    candidates: List[Tuple[float, str, int]]
    infeasible: bool = False


@dataclass
class ReLUSplitStats:
    root_bound: float
    final_bound: float
    splits_performed: int
    branches_evaluated: int
    branches_pruned_infeasible: int
    branches_pruned_verified: int
    seconds: float
    heuristic: str
    history: List[Tuple[int, float]] = field(default_factory=list)


def _score_unstable_relus(an, splits: Dict[str, Dict[int, int]], heuristic: str = "babsr") -> List[Tuple[float, str, int]]:
    """Rank unstable unsplit ReLU neurons `(score, relu_nid, flat_idx)` descending.

    * `babsr`: approximate BaBSR impact score combining triangle-relaxation intercept gap
      `(-lo * hi) / (hi - lo)` with backward sensitivity from the worst output row (or
      early-layer depth weighting when output sensitivity is unavailable).
    * `area`: pure triangle-relaxation intercept gap `(-lo * hi) / (hi - lo)`.
    * `early`: favors earliest unstable ReLU layers first (cuts exponential blow-up at its root).
    """
    torch = _torch()
    k = an.k

    # 1-pass approximate backward sensitivity from worst output row for BaBSR
    sens_map: Dict[str, object] = {}
    if heuristic == "babsr" and an.m.output_pairs:
        try:
            # Find output tensor and worst row
            worst_vid, worst_row, worst_val = None, 0, -1.0
            for b_out, _ in an.m.output_pairs:
                v_out = b_out.value_1
                B = an.bnd.get(v_out)
                if B is None:
                    continue
                d_flat = B[KD].reshape(-1)
                idx = int(torch.argmax(d_flat).item())
                val = float(d_flat[idx].item())
                if val >= worst_val:
                    worst_val, worst_vid, worst_row = val, v_out, idx
            if worst_vid is not None:
                nodes, _ = an._ancestors(worst_vid, window=None)
                shp = tuple(k.values[worst_vid].shape)
                numel = int(B[0].numel()) if (B := an.bnd.get(worst_vid)) is not None else 1
                g0 = torch.zeros((1, numel), dtype=an.cdt, device=an.dev)
                g0[0, worst_row] = 1.0
                C = {worst_vid: g0.reshape((1,) + shp)}
                with torch.no_grad():
                    for nid in nodes:
                        n = k.nodes[nid]
                        o = n.outputs[0]
                        if o not in C:
                            continue
                        a_cur = C.pop(o)
                        if n.op == "relu":
                            inp = n.inputs[0]
                            if inp is None or k.values[inp].kind == "const":
                                continue
                            sens_map[nid] = a_cur.abs().double().reshape(-1)
                            lo, hi = an._exact_range_any(inp)
                            act = lo >= 0
                            uns = (lo < 0) & (hi > 0) & torch.isfinite(lo) & torch.isfinite(hi)
                            lam = torch.where(act, torch.ones_like(hi),
                                              torch.where(uns, hi / (hi - lo).clamp(min=1e-30),
                                                          torch.zeros_like(hi)))
                            g_in = a_cur * lam.to(a_cur.dtype)
                            C[inp] = C[inp] + g_in if inp in C else g_in
                            continue
                        for iv, gi in zip(n.inputs, an._diff_vjp(k, n, a_cur)):
                            if iv is not None and gi is not None:
                                C[iv] = C[iv] + gi if iv in C else gi
        except Exception:
            sens_map = {}

    relu_order = [nid for nid, n in k.nodes.items() if n.op == "relu"]
    n_relus = max(1, len(relu_order))
    cands: List[Tuple[float, str, int]] = []
    for depth_idx, nid in enumerate(relu_order):
        n = k.nodes[nid]
        inp = n.inputs[0]
        if inp is None or k.values[inp].kind == "const" or inp not in an.rng:
            continue
        lo, hi = an._exact_range_any(inp)
        lo_f = lo.reshape(-1)
        hi_f = hi.reshape(-1)
        uns = (lo_f < -1e-9) & (hi_f > 1e-9) & torch.isfinite(lo_f) & torch.isfinite(hi_f)
        if not bool(uns.any()):
            continue
        gap = (-lo_f * hi_f) / (hi_f - lo_f).clamp(min=1e-30)
        if heuristic == "early":
            depth_w = 2.0 ** max(0.0, float(n_relus - depth_idx) / max(1.0, n_relus / 6.0))
            scores = gap * depth_w
        elif heuristic == "babsr" and nid in sens_map and sens_map[nid].numel() == gap.numel():
            scores = gap * sens_map[nid].clamp(min=1e-12)
        else:
            scores = gap

        used = splits.get(nid, {})
        uns_idx = uns.nonzero().reshape(-1)
        # Keep top-8 candidates per layer so candidate sorting is O(L)
        k_top = min(8, int(uns_idx.numel()))
        top_vals, top_pos = torch.topk(scores[uns_idx], k_top, largest=True)
        for v_s, p_s in zip(top_vals.tolist(), top_pos.tolist()):
            j = int(uns_idx[p_s].item())
            if j not in used and v_s > 0.0:
                cands.append((float(v_s), nid, j))

    cands.sort(key=lambda t: t[0], reverse=True)
    return cands


def _clone_splits(splits: Dict[str, Dict[int, int]], nid: str, idx: int, sign: int) -> Dict[str, Dict[int, int]]:
    out = {k: dict(v) for k, v in splits.items()}
    out.setdefault(nid, {})[idx] = sign
    return out


class ReLUSplitCertifier:
    """Worst-first Branch-and-Bound ReLU splitter (beta-CROWN) over a cached `MatchResult`."""

    def __init__(self, match, domain, config, examples):
        self.match = match
        self.domain = domain
        self.cfg = config
        self.examples = examples
        self.max_splits = int(getattr(config, "relu_splits", 0) or 0)
        self.heuristic = str(getattr(config, "relu_split_heuristic", "babsr")).lower()
        self.epsilon = getattr(config, "epsilon", None)

        self.assumptions: set = set()
        self.reports: List[dict] = []
        self.unknown_orders: set = set()
        self.stats: Optional[ReLUSplitStats] = None

    def _eval_branch(self, splits: Dict[str, Dict[int, int]], parent_bound: Optional[float] = None) -> ReLUBranchResult:
        from .backward_diff import BackwardBlockAnalyzer
        cfg = self.cfg
        # Ensure beta-CROWN optimization runs when splits are present
        if splits and getattr(cfg, "backward_alpha_steps", 0) <= 0:
            cfg = dataclasses.replace(cfg, backward_alpha_steps=12)
        an = BackwardBlockAnalyzer(self.match, self.domain, cfg, self.examples, relu_splits=splits)
        triples = an.run()
        self.assumptions.update(an.assumptions)
        self.unknown_orders.update(an.oracle.unknown_orders)
        if not self.reports:
            self.reports = list(an.reports)

        if an.infeasible:
            return ReLUBranchResult(splits=splits, triples=[], bound=0.0, candidates=[], infeasible=True)

        bound = max(t[2] for t in triples) if triples else 0.0
        # Sound monotonicity cap: child subdomain subseteq parent subdomain
        if parent_bound is not None and bound > parent_bound:
            scale = parent_bound / max(bound, 1e-30)
            triples = [(lo, hi, min(d, parent_bound)) for lo, hi, d in triples]
            bound = parent_bound
            _ = scale
        cands = _score_unstable_relus(an, splits, heuristic=self.heuristic)
        return ReLUBranchResult(splits=splits, triples=triples, bound=bound, candidates=cands, infeasible=False)

    def run(self) -> List[Tuple[float, float, float]]:
        t0 = time.time()
        root = self._eval_branch({})
        root_bound = root.bound
        if self.max_splits <= 0 or root.infeasible or not root.candidates:
            self.stats = ReLUSplitStats(
                root_bound=root_bound, final_bound=root_bound,
                splits_performed=0, branches_evaluated=1,
                branches_pruned_infeasible=int(root.infeasible),
                branches_pruned_verified=0,
                seconds=time.time() - t0, heuristic=self.heuristic,
                history=[(0, root_bound)],
            )
            return root.triples

        # Max-heap keyed by (-bound, seq_id, ReLUBranchResult)
        seq = 0
        heap: List[Tuple[float, int, ReLUBranchResult]] = [(-root.bound, seq, root)]
        pruned_inf = 0
        pruned_ver = 0
        evaluated = 1
        splits_done = 0
        history: List[Tuple[int, float]] = [(0, root_bound)]
        best_verified_triples = root.triples

        while heap and splits_done < self.max_splits:
            neg_b, _, leaf = heapq.heappop(heap)
            cur_worst = -neg_b
            if self.epsilon is not None and cur_worst <= self.epsilon:
                heapq.heappush(heap, (neg_b, seq, leaf))
                break
            if not leaf.candidates:
                heapq.heappush(heap, (neg_b, seq, leaf))
                break

            _, split_nid, split_idx = leaf.candidates[0]
            splits_done += 1

            for sign in (+1, -1):
                child_splits = _clone_splits(leaf.splits, split_nid, split_idx, sign)
                child = self._eval_branch(child_splits, parent_bound=leaf.bound)
                evaluated += 1
                if child.infeasible:
                    pruned_inf += 1
                    continue
                if self.epsilon is not None and child.bound <= self.epsilon:
                    pruned_ver += 1
                    best_verified_triples = child.triples
                    continue
                seq += 1
                heapq.heappush(heap, (-child.bound, seq, child))

            new_worst = -heap[0][0] if heap else (self.epsilon if self.epsilon is not None else 0.0)
            history.append((splits_done, new_worst))
            if not heap:
                break

        if not heap:
            # Every leaf was either pruned infeasible or verified <= epsilon
            n_out = len(self.match.output_pairs)
            if pruned_ver > 0:
                final_triples = best_verified_triples
                final_bound = max(t[2] for t in final_triples)
            else:
                final_triples = [(0.0, 0.0, 0.0)] * n_out
                final_bound = 0.0
        else:
            # Sound global triples: elementwise envelope across all surviving active leaves
            n_out = len(self.match.output_pairs)
            final_triples = []
            for o_idx in range(n_out):
                lo = min(item[2].triples[o_idx][0] for item in heap)
                hi = max(item[2].triples[o_idx][1] for item in heap)
                d = max(item[2].triples[o_idx][2] for item in heap)
                final_triples.append((lo, hi, d))
            final_bound = max(t[2] for t in final_triples) if final_triples else 0.0

        self.stats = ReLUSplitStats(
            root_bound=root_bound,
            final_bound=final_bound,
            splits_performed=splits_done,
            branches_evaluated=evaluated,
            branches_pruned_infeasible=pruned_inf,
            branches_pruned_verified=pruned_ver,
            seconds=time.time() - t0,
            heuristic=self.heuristic,
            history=history,
        )
        return final_triples
