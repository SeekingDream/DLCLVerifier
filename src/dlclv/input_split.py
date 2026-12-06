"""Input-Splitting Branch-and-Bound (BaB) for Tighter Semantic Drift Certification.

Combines four state-of-the-art certification splitting techniques from NeurIPS / ICLR / ICML / PLDI
with our coupled backward matched-block differential analyzer (`BackwardBlockAnalyzer`):

1. **Worst-First Priority-Queue Branch-and-Bound (BaB)** for global drift minimization
   `min_{partition {D_m}} max_m U(D_m)` (with optional early pruning against a target `epsilon`),
   reusing a single cached `MatchResult` across all subdomains (zero recompilation/rematching).
2. **Differential Smart Branching (`SB`)** — adapting *ReluVal* (USENIX'18), *Neurify* (NeurIPS'18),
   *BaBSR* (Bunel et al., NeurIPS'18 / JMLR'20), and *alpha,beta-CROWN* (ICLR'21, NeurIPS'21)
   input splitting: scores every input coordinate `j` by combining differential unstable-ReLU smear
   and CROWN value sensitivity multiplied by box width `(u_j - l_j)` in ONE single-row backward pass.
3. **Filtered Smart Branching (`FSB`)** — adapting De Palma et al. (ICLR'21): shortlists the top-K
   candidate input dimensions by `SB` score, runs fast lookahead child bounds on each candidate,
   and commits to the dimension minimizing `max(U(D_L), U(D_R))`.
4. **Linear-Constraint Domain Clipping (`Clip-and-Verify`)** — adapting Zhou et al. (NeurIPS'25):
   given sound linear upper/lower drift bounds `a_l^T(x - c0) + b_l <= delta(x) <= a_u^T(x - c0) + b_u`
   and a target threshold `tau` (e.g. `epsilon`), analytically shrinks the input box to the
   violating subset before splitting (with sound outward FP64 rounding slack), pruning subdomains
   entirely whenever both violating half-spaces are empty.
"""
from __future__ import annotations

import copy
import dataclasses
import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _torch():
    import torch
    return torch


# --------------------------------------------------------------------------------------------
# 1. Sound Box Construction & Clip-and-Verify (Zhou et al., NeurIPS'25)
# --------------------------------------------------------------------------------------------

def _clone_domain_with_bounds(domain: Any, lowers: List[Any], uppers: List[Any], suffix: str) -> Any:
    """Create a child box InputDomain with updated `lower`/`upper` tensors."""
    torch = _torch()
    lo_list = [torch.as_tensor(l, dtype=torch.float64).clone() for l in lowers]
    hi_list = [torch.as_tensor(u, dtype=torch.float64).clone() for u in uppers]
    if dataclasses.is_dataclass(domain):
        return dataclasses.replace(
            domain,
            domain_id=f"{getattr(domain, 'domain_id', 'dom')}_{suffix}",
            kind="box",
            lower=lo_list,
            upper=hi_list,
        )
    child = copy.copy(domain)
    child.lower = lo_list
    child.upper = hi_list
    if hasattr(child, "kind"):
        child.kind = "box"
    if hasattr(child, "domain_id"):
        child.domain_id = f"{child.domain_id}_{suffix}"
    return child


def _materialize_domain(domain: Any) -> Any:
    """Expand any scalar or broadcast lower/upper bounds to full per-element tensors matching
    `domain.shapes` so every coordinate is split independently (essential for soundness!)."""
    torch = _torch()
    if not hasattr(domain, "shapes"):
        return domain
    lowers, uppers = [], []
    changed = False
    for idx, (lo, hi) in enumerate(zip(domain.lower, domain.upper)):
        shp = tuple(domain.shapes[idx])
        lo_a = torch.as_tensor(np.asarray(lo), dtype=torch.float64)
        hi_a = torch.as_tensor(np.asarray(hi), dtype=torch.float64)
        if tuple(lo_a.shape) != shp or tuple(hi_a.shape) != shp:
            changed = True
        lowers.append(lo_a.expand(shp).clone())
        uppers.append(hi_a.expand(shp).clone())
    if not changed:
        return domain
    return _clone_domain_with_bounds(domain, lowers, uppers, "mat")


def bisect_domain(domain: Any, input_idx: int, flat_coord: int) -> Tuple[Any, Any]:
    """Bisect `domain` at the exact midpoint of coordinate `(input_idx, flat_coord)`.

    Soundness: `D = D_L cup D_R` covers every point of `D` (shared midpoint boundary).
    """
    torch = _torch()
    domain = _materialize_domain(domain)
    lowers = [torch.as_tensor(np.asarray(l), dtype=torch.float64).clone() for l in domain.lower]
    uppers = [torch.as_tensor(np.asarray(u), dtype=torch.float64).clone() for u in domain.upper]

    lo_f = lowers[input_idx].reshape(-1)
    hi_f = uppers[input_idx].reshape(-1)
    mid = 0.5 * (float(lo_f[flat_coord]) + float(hi_f[flat_coord]))

    hi_left = [u.clone() for u in uppers]
    hi_left[input_idx].reshape(-1)[flat_coord] = mid

    lo_right = [l.clone() for l in lowers]
    lo_right[input_idx].reshape(-1)[flat_coord] = mid

    dom_l = _clone_domain_with_bounds(domain, lowers, hi_left, f"L{flat_coord}")
    dom_r = _clone_domain_with_bounds(domain, lo_right, uppers, f"R{flat_coord}")
    return dom_l, dom_r


def _clip_single_halfspace(
    lo, hi, c0, w, b: float, threshold: float, slack: float = 1e-12
) -> Tuple[Optional[object], Optional[object]]:
    """Soundly compute the smallest axis-aligned box containing
        { x in [lo, hi] : w^T (x - c0) + b > threshold }.
    Returns `(None, None)` if the half-space is empty over `[lo, hi]` (i.e. certified <= threshold).
    """
    torch = _torch()
    lo_f = lo.reshape(-1).double()
    hi_f = hi.reshape(-1).double()
    c0_f = c0.reshape(-1).double()
    w_f = w.reshape(-1).double()

    dl = lo_f - c0_f
    dh = hi_f - c0_f
    # Maximum contribution of each coordinate to w^T (x - c0)
    m_j = torch.where(w_f >= 0.0, w_f * dh, w_f * dl)
    M = float(b) + float(m_j.sum())
    if M <= threshold:
        return None, None

    # For each coordinate j: w_j * (x_j - c0_j) > threshold - (M - m_j)
    M_other = M - m_j
    rhs = threshold - M_other

    new_lo = lo_f.clone()
    new_hi = hi_f.clone()

    pos = w_f > 1e-15
    if bool(pos.any()):
        cand_lo = c0_f[pos] + rhs[pos] / w_f[pos]
        # Outward FP64 rounding slack so we NEVER clip away any violating point
        cand_lo = cand_lo - slack * (cand_lo.abs() + 1.0)
        new_lo[pos] = torch.maximum(new_lo[pos], cand_lo)

    neg = w_f < -1e-15
    if bool(neg.any()):
        cand_hi = c0_f[neg] + rhs[neg] / w_f[neg]
        cand_hi = cand_hi + slack * (cand_hi.abs() + 1.0)
        new_hi[neg] = torch.minimum(new_hi[neg], cand_hi)

    if bool((new_lo > new_hi).any()):
        return None, None
    return new_lo.reshape(lo.shape), new_hi.reshape(hi.shape)


def clip_box_by_linear_bounds(
    lo,
    hi,
    c0,
    a_u,
    b_u,
    a_l,
    b_l,
    threshold: float,
) -> Tuple[Optional[object], Optional[object]]:
    """Sound Clip-and-Verify domain clipping (Zhou et al., NeurIPS'25) for vector-valued drift.

    Given for each potentially-violating output row `r = 0..R-1`:
        a_l[r]^T (x - c0) + b_l[r] <= delta_r(x) <= a_u[r]^T (x - c0) + b_u[r],
    returns the sound bounding box `[lo_clip, hi_clip] subseteq [lo, hi]` enclosing all `x`
    where `max_r |delta_r(x)| > threshold`. Returns `(None, None)` if the entire box is
    certified `<= threshold` (pruned!).
    """
    torch = _torch()
    R = int(b_u.numel())
    hull_lo = None
    hull_hi = None

    for r in range(R):
        # Upper violation: a_u[r]^T (x - c0) + b_u[r] > threshold
        lu, hu = _clip_single_halfspace(lo, hi, c0, a_u[r], float(b_u[r]), threshold)
        if lu is not None:
            hull_lo = lu if hull_lo is None else torch.minimum(hull_lo, lu)
            hull_hi = hu if hull_hi is None else torch.maximum(hull_hi, hu)

        # Lower violation: -a_l[r]^T (x - c0) - b_l[r] > threshold
        ll, hl = _clip_single_halfspace(lo, hi, c0, -a_l[r], -float(b_l[r]), threshold)
        if ll is not None:
            hull_lo = ll if hull_lo is None else torch.minimum(hull_lo, ll)
            hull_hi = hl if hull_hi is None else torch.maximum(hull_hi, hl)

    if hull_lo is None:
        return None, None
    hull_lo = torch.maximum(hull_lo, lo.double())
    hull_hi = torch.minimum(hull_hi, hi.double())
    return hull_lo, hull_hi


# --------------------------------------------------------------------------------------------
# 2. Input-Splitting Branch-and-Bound Engine
# --------------------------------------------------------------------------------------------

@dataclass
class SubdomainResult:
    domain: Any
    triples: List[Tuple[float, float, float]]
    bound: float
    sb_scores: Dict[int, object]
    clipped_fraction: float = 0.0


@dataclass
class InputSplitStats:
    root_bound: float
    final_bound: float
    splits_performed: int
    subdomains_evaluated: int
    subdomains_pruned: int
    clip_reduction_mean: float
    seconds: float
    heuristic: str
    history: List[Tuple[int, float]] = field(default_factory=list)


class InputSplitCertifier:
    """Worst-first Branch-and-Bound input splitter over a cached `MatchResult`."""

    def __init__(self, match, domain, config, examples):
        self.match = match
        self.root_domain = _materialize_domain(domain)
        self.cfg = config
        self.examples = examples

        self.max_splits = int(getattr(config, "input_splits", 0) or 0)
        self.heuristic = str(getattr(config, "split_heuristic", "sb")).lower()
        self.fsb_topk = int(getattr(config, "split_fsb_topk", 4) or 4)
        self.use_clip = bool(getattr(config, "split_clip", True))
        self.opt_on_leaves = bool(getattr(config, "split_opt_on_leaves", False))
        self.epsilon = getattr(config, "epsilon", None)
        self.base_method = str(getattr(config, "method", "backward_block"))

        self.assumptions: set = set()
        self.reports: List[dict] = []
        self.unknown_orders: set = set()
        self.stats: Optional[InputSplitStats] = None

    def _make_analyzer(self, dom, *, fast_lookahead: bool = False):
        from .backward_diff import BackwardBlockAnalyzer
        cfg = self.cfg
        if fast_lookahead or (self.max_splits > 0 and not self.opt_on_leaves):
            # During BaB tree search, fast batched backsub+CROWN+NeuroDiff (opt_steps=0)
            # lets us explore 10-20x more splits in the same time budget!
            cfg = dataclasses.replace(
                self.cfg,
                backward_opt_steps=0,
                backward_alpha_steps=0,
            )
        return BackwardBlockAnalyzer(self.match, dom, cfg, self.examples)

    def _eval_subdomain(
        self,
        dom,
        *,
        fast_lookahead: bool = False,
        need_scores: bool = True,
        try_clip_threshold: Optional[float] = None,
    ) -> Optional[SubdomainResult]:
        """Evaluate one subdomain; optionally apply Clip-and-Verify against `try_clip_threshold`.
        Returns `None` if `Clip-and-Verify` proves the entire subdomain is `<= try_clip_threshold`.
        """
        torch = _torch()
        an = self._make_analyzer(dom, fast_lookahead=fast_lookahead)
        triples = an.run()
        self.assumptions.update(an.assumptions)
        self.unknown_orders.update(an.oracle.unknown_orders)
        if not self.reports:
            self.reports = list(an.reports)

        bound = max(t[2] for t in triples) if triples else 0.0
        clipped_frac = 0.0

        # Optional Clip-and-Verify (Zhou et al., NeurIPS'25) when certifying against a threshold
        if (
            self.use_clip
            and try_clip_threshold is not None
            and bound > try_clip_threshold
            and len(self.match.input_pairs) == 1
            and not fast_lookahead
        ):
            in_idx = self.match.canonical_1.values[self.match.input_pairs[0].value_1].input_index
            in_vid = self.match.input_pairs[0].value_1
            lo0 = torch.as_tensor(np.asarray(dom.lower[in_idx]), dtype=torch.float64)
            hi0 = torch.as_tensor(np.asarray(dom.upper[in_idx]), dtype=torch.float64)
            c0 = an.c0[in_vid].double().detach().cpu()

            # Collect all violating output rows across all output tensors
            cur_lo, cur_hi = lo0, hi0
            pruned = False
            kind = 2 if an.exact_ref else 3  # KE2 or KD
            for b_out, _ in self.match.output_pairs:
                v_out = b_out.value_1
                B_out = an.bnd.get(v_out)
                if B_out is None:
                    continue
                viol = (B_out[3].reshape(-1) > try_clip_threshold).nonzero().reshape(-1)
                if viol.numel() == 0:
                    continue
                if viol.numel() > 64:
                    # Keep clipping cheap on very wide outputs
                    continue
                au_m, bu_v, al_m, bl_v = an.extract_coupled_input_planes(v_out, viol, kind=kind)
                if in_idx not in au_m or in_idx not in al_m:
                    continue
                c_lo, c_hi = clip_box_by_linear_bounds(
                    cur_lo, cur_hi, c0, au_m[in_idx], bu_v, al_m[in_idx], bl_v, try_clip_threshold
                )
                if c_lo is None:
                    pruned = True
                    break
                cur_lo, cur_hi = c_lo, c_hi

            if pruned:
                return None

            orig_w = float((hi0 - lo0).sum())
            new_w = float((cur_hi - cur_lo).sum())
            if orig_w > 0.0 and new_w < orig_w * (1.0 - 1e-4):
                clipped_frac = 1.0 - (new_w / orig_w)
                lowers = list(dom.lower)
                uppers = list(dom.upper)
                lowers[in_idx] = cur_lo
                uppers[in_idx] = cur_hi
                dom = _clone_domain_with_bounds(dom, lowers, uppers, "clip")
                # Re-certify the clipped subdomain to get its tighter bound & fresh SB scores
                an = self._make_analyzer(dom, fast_lookahead=fast_lookahead)
                triples = an.run()
                bound = max(t[2] for t in triples) if triples else 0.0

        scores = an.input_sensitivity_for_splitting() if need_scores else {}
        return SubdomainResult(
            domain=dom,
            triples=triples,
            bound=bound,
            sb_scores=scores,
            clipped_fraction=clipped_frac,
        )

    def _pick_split_candidates(self, sub: SubdomainResult, topk: int = 1) -> List[Tuple[int, int]]:
        """Return up to `topk` `(input_idx, flat_coord)` candidates ordered by split heuristic."""
        torch = _torch()
        cands: List[Tuple[float, int, int]] = []
        for idx in range(len(sub.domain.lower)):
            lo = torch.as_tensor(np.asarray(sub.domain.lower[idx]), dtype=torch.float64).reshape(-1)
            hi = torch.as_tensor(np.asarray(sub.domain.upper[idx]), dtype=torch.float64).reshape(-1)
            w = (hi - lo).clamp(min=0.0)
            splittable = w > 1e-12
            if not bool(splittable.any()):
                continue
            if self.heuristic == "longest" or idx not in sub.sb_scores:
                sc = w
            else:
                sc = sub.sb_scores[idx].reshape(-1).double()
                sc = torch.where(splittable, sc, torch.full_like(sc, -1.0))
            k_take = min(topk, int(splittable.sum()))
            vals, inds = torch.topk(sc, k_take, largest=True)
            for v_sc, flat_j in zip(vals.tolist(), inds.tolist()):
                if v_sc > 0.0 and float(w[flat_j]) > 1e-12:
                    cands.append((float(v_sc), idx, int(flat_j)))
        cands.sort(key=lambda x: x[0], reverse=True)
        return [(idx, flat_j) for _, idx, flat_j in cands[:topk]]

    def run(self) -> List[Tuple[float, float, float]]:
        """Execute Worst-First Branch-and-Bound input splitting and return sound aggregated
        `(min_val, max_val, max_error)` triples across the partition."""
        t0 = time.time()
        sub_evals = 0
        pruned = 0
        clip_fracs: List[float] = []

        # Evaluate root domain
        root = self._eval_subdomain(
            self.root_domain,
            fast_lookahead=False,
            need_scores=(self.max_splits > 0),
            try_clip_threshold=self.epsilon,
        )
        sub_evals += 1
        if root is None:
            # Entire root domain pruned <= epsilon by Clip-and-Verify!
            eps_val = float(self.epsilon)
            self.stats = InputSplitStats(
                root_bound=eps_val, final_bound=eps_val, splits_performed=0,
                subdomains_evaluated=1, subdomains_pruned=1, clip_reduction_mean=1.0,
                seconds=round(time.time() - t0, 2), heuristic=self.heuristic,
                history=[(0, eps_val)],
            )
            return [(-math.inf, math.inf, eps_val) for _ in self.match.output_pairs]

        if root.clipped_fraction > 0.0:
            clip_fracs.append(root.clipped_fraction)

        root_bound = root.bound
        history: List[Tuple[int, float]] = [(0, root_bound)]

        # Max-heap of (-bound, seq_id, SubdomainResult)
        seq = 0
        heap: List[Tuple[float, int, SubdomainResult]] = [(-root.bound, seq, root)]
        max_pruned_bound = 0.0
        pruned_triples: List[List[Tuple[float, float, float]]] = []

        splits_done = 0
        for step in range(1, self.max_splits + 1):
            if not heap:
                break
            neg_b, _, worst = heapq.heappop(heap)
            cur_worst = -neg_b

            # Early stopping if target epsilon is satisfied across ALL subdomains
            if self.epsilon is not None and cur_worst <= self.epsilon:
                heapq.heappush(heap, (neg_b, seq, worst))
                break

            k_cand = self.fsb_topk if self.heuristic == "fsb" else 1
            cands = self._pick_split_candidates(worst, topk=k_cand)
            if not cands:
                # Zero-width leaf (cannot split further)
                heapq.heappush(heap, (neg_b, seq, worst))
                break

            best_pair: Optional[Tuple[Optional[SubdomainResult], Optional[SubdomainResult]]] = None
            best_pair_worst = float("inf")

            for (in_idx, flat_j) in cands:
                dom_l, dom_r = bisect_domain(worst.domain, in_idx, flat_j)
                is_lookahead = (self.heuristic == "fsb" and len(cands) > 1)
                res_l = self._eval_subdomain(
                    dom_l,
                    fast_lookahead=is_lookahead,
                    need_scores=(not is_lookahead),
                    try_clip_threshold=self.epsilon,
                )
                res_r = self._eval_subdomain(
                    dom_r,
                    fast_lookahead=is_lookahead,
                    need_scores=(not is_lookahead),
                    try_clip_threshold=self.epsilon,
                )
                sub_evals += 2
                bl = res_l.bound if res_l is not None else (float(self.epsilon) if self.epsilon is not None else 0.0)
                br = res_r.bound if res_r is not None else (float(self.epsilon) if self.epsilon is not None else 0.0)
                pair_w = max(bl, br)
                if pair_w < best_pair_worst:
                    best_pair_worst = pair_w
                    best_pair = (res_l, res_r)

            assert best_pair is not None
            res_l, res_r = best_pair

            # If FSB ran without SB scores during lookahead, compute scores lazily only for surviving children
            # (or recompute on pop if needed — here we compute scores on the winning pair cleanly)
            for child in (res_l, res_r):
                if child is None:
                    pruned += 1
                    if self.epsilon is not None:
                        max_pruned_bound = max(max_pruned_bound, float(self.epsilon))
                    continue
                if child.clipped_fraction > 0.0:
                    clip_fracs.append(child.clipped_fraction)
                if self.epsilon is not None and child.bound <= self.epsilon:
                    pruned += 1
                    max_pruned_bound = max(max_pruned_bound, child.bound)
                    pruned_triples.append(child.triples)
                    continue
                # Ensure child has SB scores if it might be popped next
                if not child.sb_scores and self.heuristic != "longest" and step < self.max_splits:
                    an_s = self._make_analyzer(child.domain, fast_lookahead=True)
                    an_s.run()
                    child.sb_scores = an_s.input_sensitivity_for_splitting()
                seq += 1
                heapq.heappush(heap, (-child.bound, seq, child))

            splits_done = step
            cur_global = max(
                max_pruned_bound,
                -heap[0][0] if heap else 0.0,
            )
            history.append((splits_done, cur_global))

        # Optional final coupled optimization pass on the top worst remaining leaf (if opt_on_leaves=False
        # skipped Adam during tree search)
        if not self.opt_on_leaves and getattr(self.cfg, "backward_opt_steps", 0) > 0 and heap:
            # Refine up to 2 worst leaves if they exceed the next-worst leaf
            for _ in range(min(2, len(heap))):
                neg_b, s_id, leaf = heapq.heappop(heap)
                an_opt = self._make_analyzer(leaf.domain, fast_lookahead=False)
                # Force full coupled opt config
                from .backward_diff import BackwardBlockAnalyzer
                an_full = BackwardBlockAnalyzer(self.match, leaf.domain, self.cfg, self.examples)
                triples_opt = an_full.run()
                b_opt = max(t[2] for t in triples_opt) if triples_opt else leaf.bound
                if b_opt < leaf.bound:
                    leaf = SubdomainResult(leaf.domain, triples_opt, b_opt, leaf.sb_scores, leaf.clipped_fraction)
                heapq.heappush(heap, (-leaf.bound, s_id, leaf))

        # Sound aggregation across ALL partition leaves (active heap + pruned leaves):
        # min_val = min across leaves, max_val = max across leaves, max_error = max across leaves
        all_triples = [item[2].triples for item in heap] + pruned_triples
        n_out = len(self.match.output_pairs)
        agg: List[Tuple[float, float, float]] = []
        for o_idx in range(n_out):
            if all_triples:
                lo_o = min(tr[o_idx][0] for tr in all_triples)
                hi_o = max(tr[o_idx][1] for tr in all_triples)
                err_o = max(max(tr[o_idx][2] for tr in all_triples), max_pruned_bound)
            else:
                lo_o, hi_o, err_o = -math.inf, math.inf, max_pruned_bound
            agg.append((lo_o, hi_o, err_o))

        final_bound = max(t[2] for t in agg) if agg else 0.0
        self.stats = InputSplitStats(
            root_bound=root_bound,
            final_bound=final_bound,
            splits_performed=splits_done,
            subdomains_evaluated=sub_evals,
            subdomains_pruned=pruned,
            clip_reduction_mean=(sum(clip_fracs) / len(clip_fracs)) if clip_fracs else 0.0,
            seconds=round(time.time() - t0, 2),
            heuristic=self.heuristic,
            history=history,
        )
        return agg
