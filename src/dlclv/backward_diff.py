"""Coupled Backward Matched-Block Differential Analysis (`method="backward_block"`).

Computes a sound upper bound on the semantic drift ``|P'(x) - P(x)|`` by recursively
propagating **jointly coupled linear bounds** in ``(x_k, delta_k)`` backward from the last
matched block ``B_L`` to the first matched block ``B_0`` (where ``P`` and ``P'`` share
identical inputs ``x_0 = y_0 in [l_0, u_0]``, so ``delta_0 = 0`` identically):

    underline_A_k * x_k + underline_Lam_k * delta_k + underline_c_k
        <=  delta_L  <=
    overline_A_k * x_k + overline_Lam_k * delta_k + overline_c_k

Key innovations over decoupled NeuroDiff/CROWN (`backsub.py`)
-------------------------------------------------------------
1. **Exact 21-Vertex Coupled (x, delta) ReLU Relaxation (`coupled_relu_planes`)**:
   Over the feasible 2D polygon ``P = {(x, y) : x in [l_x, u_x], y in [l_y, u_y],
   y - x in [l_d, u_d]}``, splitting along ``x = 0`` and ``y = 0`` partitions ``P`` into
   at most 4 convex sub-polygons on each of which
   ``h(x, y) = relu(y) - relu(x) - a*x - lam*(y - x)`` is strictly affine. Evaluating
   ``h`` at the at most 21 pairwise intersections of the 8 boundary lines gives the **exact**
   sound intercepts ``overline_mu(a_u, lam_u)`` and ``underline_mu(a_l, lam_l)`` for **any**
   slopes ``(a_u, lam_u, a_l, lam_l) in R^4``.
2. **Preserved Cross-Neuron (x <-> delta) Dependency**:
   Non-zero coupling ``a_u, a_l`` propagates linear sensitivity on ``x_k`` backward through
   earlier matched blocks all the way to ``x_0``, automatically capturing mutual exclusivity
   of unstable ReLUs sharing upstream activations (impossible in pure delta-space NeuroDiff).
3. **Sound Slope Optimization (Alpha-DiffCROWN)**:
   Because the 21-vertex intercepts are exact and differentiable for any parameters,
   projected Adam optimization of ``(lam_u, lam_l, a_u, a_l, alpha)`` directly tightens the
   certified output drift, followed by a final no-grad ``float64`` certification pass with
   outward safety rounding.
4. **Windowed Fast Intermediate Pass + Full-Depth Coupled Output Pass**:
   Avoids redundant 5-pass full-depth back-substitution on large intermediate CNN feature
   maps while running full-depth ``alpha``-CROWN + coupled ``(x, delta)`` optimization from
   the final matched block back to the shared input.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .backsub import (
    BacksubAnalyzer,
    KD, KE1, KE2, K64, KV,
    MIXING,
    _neurodiff_relu_planes,
    _torch,
)


# --------------------------------------------------------------------------------------------
# 1. Exact 21-Vertex Coupled (x, delta) Differential ReLU Relaxation
# --------------------------------------------------------------------------------------------

def _polygon_vertices_21(lx, ux, ly, uy, ld, ud):
    """Return `(xs, ys, feas)` of shape `(21, *shape)` covering all possible vertices of the
    4 quadrant sub-polygons `P cap Q_{+-}` of
        P = {(x, y) : lx <= x <= ux, ly <= y <= uy, ld <= y - x <= ud}.

    Outward feasibility tolerance ensures no true vertex is ever falsely discarded.
    """
    torch = _torch()
    z = torch.zeros_like(lx)

    # 9 Vertical cap Horizontal intersections: {lx, ux, 0} x {ly, uy, 0}
    xs_list = [lx, lx, lx, ux, ux, ux, z, z, z]
    ys_list = [ly, uy, z, ly, uy, z, ly, uy, z]

    # 6 Vertical cap Diagonal intersections: x in {lx, ux, 0}, y = x + {ld, ud}
    for xv in (lx, ux, z):
        xs_list.extend([xv, xv])
        ys_list.extend([xv + ld, xv + ud])

    # 6 Horizontal cap Diagonal intersections: y in {ly, uy, 0}, x = y - {ld, ud}
    for yv in (ly, uy, z):
        xs_list.extend([yv - ld, yv - ud])
        ys_list.extend([yv, yv])

    xs = torch.stack(xs_list, dim=0)
    ys = torch.stack(ys_list, dim=0)
    ds = ys - xs

    # Outward tolerance: including a slightly infeasible neighbor is strictly sound (enlarges max / shrinks min).
    scale = 1.0 + lx.abs() + ux.abs() + ly.abs() + uy.abs() + ld.abs() + ud.abs()
    eps = 1e-11 * scale
    feas = (
        (xs >= lx.unsqueeze(0) - eps.unsqueeze(0))
        & (xs <= ux.unsqueeze(0) + eps.unsqueeze(0))
        & (ys >= ly.unsqueeze(0) - eps.unsqueeze(0))
        & (ys <= uy.unsqueeze(0) + eps.unsqueeze(0))
        & (ds >= ld.unsqueeze(0) - eps.unsqueeze(0))
        & (ds <= ud.unsqueeze(0) + eps.unsqueeze(0))
    )
    # Defensive fallback: if numerical degeneracy leaves all 21 infeasible, enable box corners (sound superset)
    any_f = feas.any(dim=0, keepdim=True)
    if not bool(any_f.all()):
        fallback = torch.zeros_like(feas)
        fallback[:9] = True
        feas = torch.where(any_f, feas, fallback)
    return xs, ys, feas


def coupled_relu_planes(lx, ux, ly, uy, ld, ud, a_u, lam_u, a_l, lam_l, vertices=None):
    """Compute exact sound intercepts `(mu_u, mu_l)` for the coupled bivariate ReLU planes:

        a_l * x + lam_l * delta + mu_l  <=  relu(y) - relu(x)  <=  a_u * x + lam_u * delta + mu_u

    for all `(x, y)` with `x in [lx, ux]`, `y in [ly, uy]`, `delta = y - x in [ld, ud]`.
    100% differentiable w.r.t. `(a_u, lam_u, a_l, lam_l)` and 100% sound for ALL values.
    """
    torch = _torch()
    if vertices is None:
        xs, ys, feas = _polygon_vertices_21(lx, ux, ly, uy, ld, ud)
    else:
        xs, ys, feas = vertices

    diff_r = torch.relu(ys) - torch.relu(xs)
    ds = ys - xs

    hu = diff_r - a_u.unsqueeze(0) * xs - lam_u.unsqueeze(0) * ds
    hl = diff_r - a_l.unsqueeze(0) * xs - lam_l.unsqueeze(0) * ds

    neg_inf = torch.full_like(hu, -1e300)
    pos_inf = torch.full_like(hl, 1e300)
    mu_u = torch.where(feas, hu, neg_inf).amax(dim=0)
    mu_l = torch.where(feas, hl, pos_inf).amin(dim=0)

    # Exact zero-slack fast-path for provably stable neurons
    both_act = (lx >= 0.0) & (ly >= 0.0)
    both_dead = (ux <= 0.0) & (uy <= 0.0)
    stable = both_act | both_dead
    if bool(stable.any()):
        z0 = torch.zeros_like(lx)
        o1 = torch.ones_like(lx)
        a_u = torch.where(stable, z0, a_u)
        a_l = torch.where(stable, z0, a_l)
        lam_u = torch.where(both_act, o1, torch.where(both_dead, z0, lam_u))
        lam_l = torch.where(both_act, o1, torch.where(both_dead, z0, lam_l))
        mu_u = torch.where(stable, z0, mu_u)
        mu_l = torch.where(stable, z0, mu_l)

    return a_u, lam_u, mu_u, a_l, lam_l, mu_l


# --------------------------------------------------------------------------------------------
# 2. Backward Matched-Block Coupled Analyzer
# --------------------------------------------------------------------------------------------

class BackwardBlockAnalyzer(BacksubAnalyzer):
    """Backward differential analyzer over matched blocks with coupled `(x, delta)`
    propagation and projected-gradient optimization of ReLU/differential relaxation planes.

    Reuses `BacksubAnalyzer`'s exact operator semantics, `OrderOracle`, local rounding error
    injections, and certified L2 caps, while introducing:

    * Fast windowed intermediate tightening (skipping redundant full-depth passes on wide
      early feature maps, optionally running batched `alpha`-CROWN on compact blocks).
    * Recursive coupled `(x_k, delta_k)` backward propagation from the last matched block
      ``B_L`` to the shared input ``B_0`` (where ``delta_0 = 0``), jointly optimizing
      ``(lam_u, lam_l, a_u, a_l, alpha)`` for strictly tighter certified semantic drift.
    """

    def __init__(self, match, domain, config, examples, relu_splits: Optional[Dict[str, Dict[int, int]]] = None):
        super().__init__(match, domain, config, examples)
        self.opt_steps = int(getattr(config, "backward_opt_steps", 25))
        self.alpha_steps = int(getattr(config, "backward_alpha_steps", 12))
        self.inter_window = int(getattr(config, "backward_inter_window", 0))
        self.shared_alpha_rows = int(getattr(config, "backward_shared_alpha_rows", 64))
        self.relu_splits: Dict[str, Dict[int, int]] = {
            nid: dict(m) for nid, m in (relu_splits or {}).items() if m
        }
        self._split_inputs: Dict[str, List[Tuple[int, int]]] = {}
        for nid, smap in self.relu_splits.items():
            n = self.k.nodes.get(nid)
            if n is not None and n.op == "relu" and n.inputs and n.inputs[0] is not None:
                self._split_inputs.setdefault(n.inputs[0], []).extend(sorted(smap.items()))
        self.infeasible: bool = False
        self._mp_idx_cache: Dict[str, tuple] = {}
        self._shared_alphas_u: Dict[str, object] = {}
        self._shared_alphas_l: Dict[str, object] = {}
        self.stats["coupled_opt_seconds"] = 0.0
        self.stats["alpha_crown_seconds"] = 0.0
        self.stats["skipped_inter_tensors"] = 0
        self.stats["shared_alpha_layers"] = 0
        self.stats["ke2_mirrored_passes"] = 0
        self._build_consumer_map()

    def _apply_split_clamp(self, vid, lo, hi):
        """Apply branch ReLU split constraints (`z_j >= 0` for s=+1, `z_j <= 0` for s=-1)
        to pre-ReLU exact range `[lo, hi]` and detect provably infeasible branches."""
        sp = self._split_inputs.get(vid)
        if not sp:
            return lo, hi
        torch = _torch()
        lo_f = lo.reshape(-1).clone()
        hi_f = hi.reshape(-1).clone()
        for j, s in sp:
            if s > 0:
                if float(hi_f[j].item()) < -1e-9:
                    self.infeasible = True
                lo_f[j] = torch.maximum(lo_f[j], torch.zeros_like(lo_f[j]))
                if float(lo_f[j].item()) > float(hi_f[j].item()):
                    hi_f[j] = lo_f[j]
            else:
                if float(lo_f[j].item()) > 1e-9:
                    self.infeasible = True
                hi_f[j] = torch.minimum(hi_f[j], torch.zeros_like(hi_f[j]))
                if float(lo_f[j].item()) > float(hi_f[j].item()):
                    lo_f[j] = hi_f[j]
        return lo_f.reshape(lo.shape), hi_f.reshape(hi.shape)

    def exact_range(self, vid):
        lo, hi = super().exact_range(vid)
        if vid in self._split_inputs:
            return self._apply_split_clamp(vid, lo, hi)
        return lo, hi

    def _exact_range_any(self, vid):
        lo, hi = super()._exact_range_any(vid)
        if vid in self._split_inputs:
            return self._apply_split_clamp(vid, lo, hi)
        return lo, hi

    def _build_consumer_map(self):
        """Precompute downstream consumer classes for every tensor value in `self.k`
        so `_tighten` only runs expensive backward sweeps where they actually improve
        downstream relaxations (unstable pre-ReLU / nonlinear inputs, mixing inputs
        with loose activation range, and final outputs)."""
        k = self.k
        view_ops = {"reshape", "permute", "broadcast_to", "slice", "pad", "concat", "cast"}
        affine_ops = {
            "matmul", "conv", "batch_norm", "add", "sub", "neg",
            "avg_pool", "reduce_sum", "reduce_mean",
        } | view_ops

        direct: Dict[str, List[object]] = {}
        for n in k.nodes.values():
            for inp in n.inputs:
                if inp is not None:
                    direct.setdefault(inp, []).append(n)

        self._feeds_relu = set()
        self._feeds_other_nl = set()
        self._feeds_mixing = set()

        for vid in k.values:
            stack = list(direct.get(vid, ()))
            visited = set()
            while stack:
                n = stack.pop()
                if n.id in visited:
                    continue
                visited.add(n.id)
                op = n.op
                if op in view_ops:
                    for out in n.outputs:
                        stack.extend(direct.get(out, ()))
                    continue
                if op in MIXING:
                    self._feeds_mixing.add(vid)
                if op == "relu":
                    self._feeds_relu.add(vid)
                elif op in affine_ops:
                    continue
                elif op == "mul" and sum(
                    i is not None and k.values[i].kind != "const" for i in n.inputs
                ) <= 1:
                    continue
                elif op == "div" and len(n.inputs) > 1 and n.inputs[1] is not None and k.values[n.inputs[1]].kind == "const":
                    continue
                else:
                    self._feeds_other_nl.add(vid)

    # ---- differentiable max_pool adjoint (no nested autograd.grad) ----

    def _max_pool_vjp_diff(self, k, n, c_in):
        """Differentiable VJP through `max_pool2d` using precomputed argmax indices."""
        torch = _torch()
        F = torch.nn.functional
        inp = n.inputs[0]
        x0 = self.c0[inp].double()
        p, k_, st, dil = self._pool_args(n.attrs)
        key = n.id
        if key not in self._mp_idx_cache:
            xp = F.pad(x0, p, value=-math.inf)
            _, idx = F.max_pool2d(xp, k_, st, 0, dil, ceil_mode=n.attrs.get("ceil_mode", False),
                                  return_indices=True)
            self._mp_idx_cache[key] = (idx, tuple(xp.shape), p)
        idx, xp_shape, pads = self._mp_idx_cache[key]
        Bn = c_in.shape[0]
        N, C, Hp, Wp = xp_shape
        flat_out = torch.zeros((Bn, N, C, Hp * Wp), dtype=c_in.dtype, device=c_in.device)
        idx_exp = idx.reshape(1, N, C, -1).expand(Bn, N, C, -1)
        flat_out = flat_out.scatter_add(3, idx_exp, c_in.reshape(Bn, N, C, -1))
        out_p = flat_out.reshape(Bn, N, C, Hp, Wp)
        # Unpad (pads = (w_l, w_r, h_t, h_b))
        wl, wr, ht, hb = pads
        h_end = Hp - hb if hb > 0 else Hp
        w_end = Wp - wr if wr > 0 else Wp
        return out_p[:, :, :, ht:h_end, wl:w_end]

    def _diff_vjp(self, k, n, c):
        """Differentiable linear adjoint for `pvjp` (replaces autograd-based max_pool with scatter)."""
        torch = _torch()
        op = n.op
        if op == "max_pool":
            unstable = self._max_unstable(k, n)
            if bool(unstable.all()):
                return [None]
            c_stab = c * (~unstable).to(c.dtype).unsqueeze(0)
            return [self._max_pool_vjp_diff(k, n, c_stab)]
        return self.pvjp(k, n, c)

    # ---- Alpha-CROWN for tightening activation bounds [l_k, u_k] ----

    def _select_shared_alpha_rows(self, shp: tuple, rows, v_rad, max_rows: int):
        """Select up to `max_rows` high-impact target rows for shared-alpha optimization.
        On 4D CNN feature maps `(N, C, H, W)`, stratifies across the worst channels first
        so shared ReLU slopes tighten the full feature map rather than one spatial cluster."""
        torch = _torch()
        if rows.numel() <= max_rows:
            return rows
        vr_flat = v_rad.reshape(-1)
        if len(shp) == 4 and shp[1] >= 2:
            C = shp[1]
            spatial = shp[2] * shp[3]
            # Channel index of each active row (works for N=1 and batched N>=1)
            ch_of = (rows // spatial) % C
            vals = vr_flat[rows]
            # Sort active rows by descending radius; pick the first (worst) row per channel
            order = torch.argsort(vals, descending=True)
            sorted_rows = rows[order]
            sorted_ch = ch_of[order].tolist()
            picked = []
            seen_ch = set()
            leftover = []
            for r_val, c_val in zip(sorted_rows.tolist(), sorted_ch):
                if c_val not in seen_ch and len(picked) < max_rows:
                    seen_ch.add(c_val)
                    picked.append(r_val)
                else:
                    leftover.append(r_val)
                if len(picked) >= max_rows:
                    break
            if len(picked) < max_rows and leftover:
                picked.extend(leftover[: max_rows - len(picked)])
            return torch.tensor(picked, dtype=rows.dtype, device=rows.device)
        _, top_idx = torch.topk(vr_flat[rows], max_rows, largest=True)
        return rows[top_idx]

    def _optimize_dual_alphas(
        self,
        vid,
        opt_rows,
        nodes,
        relu_nodes,
        *,
        steps: int,
        warm_start: bool = True,
    ):
        """Optimize independent ReLU lower slopes `(alpha_u, alpha_l) in [0, 1]^2` — and, when
        branch ReLU splits are active (`self.relu_splits`), beta-CROWN Lagrange multipliers
        `(beta_u, beta_l) >= 0` — on `opt_rows` using Adam with cosine LR decay.

        Returns `(eval_pass_fn, heur_au, heur_al, best_au, best_al, best_bu, best_bl, improved)`."""
        torch = _torch()
        k = self.k
        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        Bn = int(opt_rows.numel())
        c0_rows = self.c0[vid].double().reshape(-1)[opt_rows]

        # Precompute fixed ReLU data & heuristic initialization 1[lo + hi > 0]
        relu_info = {}
        heur_u: Dict[str, object] = {}
        heur_l: Dict[str, object] = {}
        for nid in relu_nodes:
            inp = k.nodes[nid].inputs[0]
            lo, hi = self._exact_range_any(inp)
            cz = self.c0[inp].double()
            cy = torch.relu(cz)
            act = lo >= 0
            ina = hi <= 0
            uns_f = (~act) & (~ina) & torch.isfinite(lo) & torch.isfinite(hi)
            denom = torch.where(uns_f, (hi - lo).clamp(min=1e-30), torch.ones_like(hi))
            lam = torch.where(act, torch.ones_like(hi),
                              torch.where(uns_f, hi / denom, torch.zeros_like(hi)))
            mu = torch.where(uns_f, (-hi * lo) / denom, torch.zeros_like(hi))
            # Exact deviation-coordinate biases (no clamp needed when split pushes c0 outside [lo, hi])
            d_mu_u = torch.where(uns_f, (lam * cz + mu - cy).clamp(min=0.0), lam * cz - cy)
            init_a = torch.where(act, torch.ones_like(hi),
                                 torch.where(uns_f & ((lo + hi) > 0), torch.ones_like(hi),
                                             torch.zeros_like(hi)))
            relu_info[nid] = (inp, act, uns_f, cz, cy, lam, d_mu_u)
            heur_u[nid] = init_a
            heur_l[nid] = init_a

        # Collect active beta-CROWN split constraints on ancestor ReLU nodes
        split_meta: Dict[str, tuple] = {}
        zero_bu: Dict[str, object] = {}
        zero_bl: Dict[str, object] = {}
        for nid in nodes:
            smap = self.relu_splits.get(nid)
            if not smap:
                continue
            inp = k.nodes[nid].inputs[0]
            if inp is None or k.values[inp].kind == "const":
                continue
            idxs = torch.tensor(list(smap.keys()), dtype=torch.long, device=self.dev)
            signs = torch.tensor(list(smap.values()), dtype=torch.float64, device=self.dev)
            cz_sp = self.c0[inp].double().reshape(-1)[idxs]
            in_shape = tuple(k.values[inp].shape)
            split_meta[nid] = (inp, idxs, signs, cz_sp, in_shape)
            zero_bu[nid] = torch.zeros((Bn, idxs.numel()), dtype=torch.float64, device=self.dev)
            zero_bl[nid] = torch.zeros((Bn, idxs.numel()), dtype=torch.float64, device=self.dev)

        eye = torch.zeros((Bn, numel), dtype=torch.float64, device=self.dev)
        eye[torch.arange(Bn, device=self.dev), opt_rows] = 1.0
        eye_sh = eye.reshape((Bn,) + shape)
        saved_cdt = self.cdt

        def eval_pass(
            au_map: Dict[str, object],
            al_map: Dict[str, object],
            dtype,
            bu_map: Optional[Dict[str, object]] = None,
            bl_map: Optional[Dict[str, object]] = None,
        ):
            self.cdt = dtype
            cu = {vid: eye_sh.to(dtype)}
            cl = {vid: eye_sh.to(dtype)}
            bu = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            bl = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                if o not in cu and o not in cl:
                    continue
                aU = cu.pop(o, None)
                aL = cl.pop(o, None)
                if n.op == "relu":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    if nid in relu_info:
                        _, act, uns_f, cz, cy, lam, d_mu_u = relu_info[nid]
                        alp_u = torch.where(act, torch.ones_like(cz),
                                            torch.where(uns_f, au_map[nid].clamp(0.0, 1.0),
                                                        torch.zeros_like(cz)))
                        alp_l = torch.where(act, torch.ones_like(cz),
                                            torch.where(uns_f, al_map[nid].clamp(0.0, 1.0),
                                                        torch.zeros_like(cz)))
                        d_mu_lu = torch.where(uns_f, (alp_u * cz - cy).clamp(max=0.0), alp_u * cz - cy)
                        d_mu_ll = torch.where(uns_f, (alp_l * cz - cy).clamp(max=0.0), alp_l * cz - cy)
                    else:
                        lo, hi = self._exact_range_any(inp)
                        cz = self.c0[inp].double()
                        cy = torch.relu(cz)
                        act = lo >= 0
                        lam = torch.where(act, torch.ones_like(lo), torch.zeros_like(lo))
                        alp_u = alp_l = lam
                        d_mu_u = d_mu_lu = d_mu_ll = lam * cz - cy
                    lam_c = lam.to(dtype)
                    alp_uc, alp_lc = alp_u.to(dtype), alp_l.to(dtype)
                    if aU is not None:
                        aUp, aUn = aU.clamp(min=0), aU.clamp(max=0)
                        bu = bu + (aUp.double() * d_mu_u + aUn.double() * d_mu_lu).reshape(Bn, -1).sum(1)
                        gU = aUp * lam_c + aUn * alp_uc
                        cu[inp] = cu[inp] + gU if inp in cu else gU
                    if aL is not None:
                        aLp, aLn = aL.clamp(min=0), aL.clamp(max=0)
                        bl = bl + (aLp.double() * d_mu_ll + aLn.double() * d_mu_u).reshape(Bn, -1).sum(1)
                        gL = aLp * alp_lc + aLn * lam_c
                        cl[inp] = cl[inp] + gL if inp in cl else gL
                    # beta-CROWN Lagrange multipliers on split constraints s_j * z_j >= 0:
                    #   upper: +beta_u * s_j * z_j >= 0  (adds +s_j*beta_u to cu[inp], +s_j*beta_u*c0 to bu)
                    #   lower: -beta_l * s_j * z_j <= 0  (adds -s_j*beta_l to cl[inp], -s_j*beta_l*c0 to bl)
                    if nid in split_meta and bu_map is not None and bl_map is not None:
                        _, idxs, signs, cz_sp, in_shp = split_meta[nid]
                        b_u = bu_map[nid].clamp(min=0.0)
                        b_l = bl_map[nid].clamp(min=0.0)
                        su = b_u * signs.unsqueeze(0)   # (Bn, K_sp)
                        sl = b_l * signs.unsqueeze(0)
                        if inp in cu:
                            bu = bu + (su * cz_sp.unsqueeze(0)).sum(1)
                            delta_u = torch.zeros((Bn, int(np.prod(in_shp))), dtype=dtype, device=self.dev)
                            delta_u = delta_u.scatter_add(1, idxs.unsqueeze(0).expand(Bn, -1), su.to(dtype))
                            cu[inp] = cu[inp] + delta_u.reshape((Bn,) + in_shp)
                        if inp in cl:
                            bl = bl - (sl * cz_sp.unsqueeze(0)).sum(1)
                            delta_l = torch.zeros((Bn, int(np.prod(in_shp))), dtype=dtype, device=self.dev)
                            delta_l = delta_l.scatter_add(1, idxs.unsqueeze(0).expand(Bn, -1), (-sl).to(dtype))
                            cl[inp] = cl[inp] + delta_l.reshape((Bn,) + in_shp)
                    continue
                if n.op == "max_pool":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    _, hi_in = self._exact_range_any(inp)
                    p_mp, k_mp, st_mp, dil_mp = self._pool_args(n.attrs)
                    u_max = torch.nn.functional.max_pool2d(
                        torch.nn.functional.pad(hi_in, p_mp, value=-math.inf),
                        k_mp, st_mp, 0, dil_mp, ceil_mode=n.attrs.get("ceil_mode", False))
                    if bool(torch.isfinite(u_max).all()):
                        unstable = self._max_unstable(k, n)
                        stable_c = (~unstable).to(dtype).unsqueeze(0)
                        y0 = self.c0[o].double()
                        d_mu_u = (u_max - y0).clamp(min=0.0) * unstable.double()
                        if aU is not None:
                            bu = bu + (aU.clamp(min=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                            c_u = aU.clamp(min=0) * stable_c + aU.clamp(max=0)
                            gU = self._max_pool_vjp_diff(k, n, c_u)
                            cu[inp] = cu[inp] + gU if inp in cu else gU
                        if aL is not None:
                            bl = bl + (aL.clamp(max=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                            c_l = aL.clamp(min=0) + aL.clamp(max=0) * stable_c
                            gL = self._max_pool_vjp_diff(k, n, c_l)
                            cl[inp] = cl[inp] + gL if inp in cl else gL
                        continue
                R = self.residual(k, n)
                if R is not None:
                    Rv = R[KV].reshape(1, -1)
                    if aU is not None:
                        bu = bu + (aU.abs().double().reshape(Bn, -1) * Rv).sum(1)
                    if aL is not None:
                        bl = bl - (aL.abs().double().reshape(Bn, -1) * Rv).sum(1)
                if aU is not None:
                    for i, gi in zip(n.inputs, self._diff_vjp(k, n, aU)):
                        if i is not None and gi is not None:
                            cu[i] = cu[i] + gi if i in cu else gi
                if aL is not None:
                    for i, gi in zip(n.inputs, self._diff_vjp(k, n, aL)):
                        if i is not None and gi is not None:
                            cl[i] = cl[i] + gi if i in cl else gi

            for v, aU in cu.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lv, hv = self._exact_range_any(v)
                    cv = self.c0[v].double()
                    dl, dh = lv - cv, hv - cv
                    bu = bu + (aU.clamp(min=0).double() * dh + aU.clamp(max=0).double() * dl).reshape(Bn, -1).sum(1)
            for v, aL in cl.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lv, hv = self._exact_range_any(v)
                    cv = self.c0[v].double()
                    dl, dh = lv - cv, hv - cv
                    bl = bl + (aL.clamp(min=0).double() * dl + aL.clamp(max=0).double() * dh).reshape(Bn, -1).sum(1)
            return c0_rows + bl, c0_rows + bu

        opt_dt = torch.float32 if saved_cdt != torch.float64 else torch.float64
        try:
            with torch.no_grad():
                hl, hu = eval_pass(heur_u, heur_l, opt_dt, zero_bu, zero_bl)
                hw = (hu - hl).clamp(min=0.0)
                heur_metric = float((hw.mean() + 0.5 * hw.max()).detach())

            start_u = {nid: p.clone() for nid, p in heur_u.items()}
            start_l = {nid: p.clone() for nid, p in heur_l.items()}
            best_metric = heur_metric

            if warm_start and not split_meta and all(nid in self._shared_alphas_u for nid in relu_nodes):
                cand_u = {nid: self._shared_alphas_u[nid] for nid in relu_nodes}
                cand_l = {nid: self._shared_alphas_l[nid] for nid in relu_nodes}
                with torch.no_grad():
                    wl, wu = eval_pass(cand_u, cand_l, opt_dt, zero_bu, zero_bl)
                    ww = (wu - wl).clamp(min=0.0)
                    warm_metric = float((ww.mean() + 0.5 * ww.max()).detach())
                if math.isfinite(warm_metric) and warm_metric < best_metric:
                    best_metric = warm_metric
                    start_u = {nid: p.clone() for nid, p in cand_u.items()}
                    start_l = {nid: p.clone() for nid, p in cand_l.items()}

            au_params = {nid: p.detach().clone().requires_grad_(True) for nid, p in start_u.items()}
            al_params = {nid: p.detach().clone().requires_grad_(True) for nid, p in start_l.items()}
            bu_params = {nid: p.detach().clone().requires_grad_(True) for nid, p in zero_bu.items()}
            bl_params = {nid: p.detach().clone().requires_grad_(True) for nid, p in zero_bl.items()}
            best_au = {nid: p.detach().clone() for nid, p in start_u.items()}
            best_al = {nid: p.detach().clone() for nid, p in start_l.items()}
            best_bu = {nid: p.detach().clone() for nid, p in zero_bu.items()}
            best_bl = {nid: p.detach().clone() for nid, p in zero_bl.items()}

            lr_init, lr_min = 0.30, 0.015
            all_params = (
                list(au_params.values()) + list(al_params.values())
                + list(bu_params.values()) + list(bl_params.values())
            )
            if all_params:
                opt = torch.optim.Adam(all_params, lr=lr_init)
                with torch.enable_grad():
                    for step in range(steps):
                        # Cosine LR decay from lr_init -> lr_min for smooth convergence
                        cos_t = 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
                        lr_now = lr_min + (lr_init - lr_min) * cos_t
                        for pg in opt.param_groups:
                            pg["lr"] = lr_now
                        opt.zero_grad()
                        ol, ou = eval_pass(au_params, al_params, opt_dt, bu_params, bl_params)
                        width = (ou - ol).clamp(min=0.0)
                        raw_obj = width.mean() + 0.5 * width.max()
                        val = float(raw_obj.detach())
                        if math.isfinite(val) and val < best_metric:
                            best_metric = val
                            best_au = {nid: p.detach().clamp(0.0, 1.0).clone() for nid, p in au_params.items()}
                            best_al = {nid: p.detach().clamp(0.0, 1.0).clone() for nid, p in al_params.items()}
                            best_bu = {nid: p.detach().clamp(min=0.0).clone() for nid, p in bu_params.items()}
                            best_bl = {nid: p.detach().clamp(min=0.0).clone() for nid, p in bl_params.items()}
                        if step + 1 >= steps or not raw_obj.requires_grad:
                            break
                        loss = raw_obj / raw_obj.detach().clamp(min=1e-12)
                        loss.backward()
                        opt.step()
                        with torch.no_grad():
                            for p in au_params.values():
                                p.clamp_(0.0, 1.0)
                            for p in al_params.values():
                                p.clamp_(0.0, 1.0)
                            for p in bu_params.values():
                                p.clamp_(min=0.0)
                            for p in bl_params.values():
                                p.clamp_(min=0.0)
        finally:
            self.cdt = saved_cdt

        improved = math.isfinite(best_metric) and best_metric < heur_metric * (1.0 - 1e-4)
        if improved and not split_meta:
            for nid in relu_nodes:
                self._shared_alphas_u[nid] = best_au[nid].detach().clone()
                self._shared_alphas_l[nid] = best_al[nid].detach().clone()
        return eval_pass, heur_u, heur_l, best_au, best_al, best_bu, best_bl, improved

    def optimize_shared_alphas(
        self,
        vid,
        rows,
        v_rad,
        shp: tuple,
        *,
        window=None,
        cur_unit=None,
        steps: int = 12,
        max_opt_rows: int = 64,
    ) -> Optional[Tuple[Dict[str, object], Dict[str, object]]]:
        """Shared-alpha CROWN optimizer for wide CNN / ResNet layers (`numel > 256`).
        Optimizes independent ReLU lower slopes `(alpha_u, alpha_l) in [0, 1]^2` on a
        channel-stratified top-K subset of rows; the resulting slopes are 100% sound for
        ALL rows of `vid` when evaluated in `_batched_multi_backsub`."""
        torch = _torch()
        k = self.k
        nodes, _ = self._ancestors(vid, window, cur_unit=cur_unit)
        relu_nodes = []
        for nid in nodes:
            n = k.nodes[nid]
            if n.op == "relu" and n.inputs[0] is not None and k.values[n.inputs[0]].kind != "const":
                lo, hi = self._exact_range_any(n.inputs[0])
                if bool(((lo < 0) & (hi > 0) & torch.isfinite(lo) & torch.isfinite(hi)).any()):
                    relu_nodes.append(nid)
        if not relu_nodes or steps <= 0:
            return None

        t0 = time.time()
        opt_rows = self._select_shared_alpha_rows(shp, rows, v_rad, max_opt_rows)
        _, _, _, best_au, best_al, _, _, improved = self._optimize_dual_alphas(
            vid, opt_rows, nodes, relu_nodes, steps=steps, warm_start=True
        )
        self.stats["alpha_crown_seconds"] += time.time() - t0
        if not improved:
            return None
        self.stats["shared_alpha_layers"] += 1
        return best_au, best_al

    def alpha_crown_bounds(self, vid, rows, window=None, cur_unit=None, steps: int = 12):
        """Alpha/Beta-CROWN backward pass optimizing dual unstable ReLU lower slopes
        `(alpha_u, alpha_l) in [0, 1]^2` (and beta-CROWN multipliers on split ReLUs)
        to tighten `[L, U]` on `F(x)` for `rows`."""
        torch = _torch()
        k = self.k
        nodes, _ = self._ancestors(vid, window, cur_unit=cur_unit)
        relu_nodes = []
        has_splits = any(nid in self.relu_splits for nid in nodes)
        for nid in nodes:
            n = k.nodes[nid]
            if n.op == "relu" and n.inputs[0] is not None and k.values[n.inputs[0]].kind != "const":
                lo, hi = self._exact_range_any(n.inputs[0])
                if bool(((lo < 0) & (hi > 0) & torch.isfinite(lo) & torch.isfinite(hi)).any()):
                    relu_nodes.append(nid)
        if (not relu_nodes and not has_splits) or steps <= 0 or rows.numel() > 1024:
            return self.crown_bounds(vid, rows, window=window, cur_unit=cur_unit)

        t0 = time.time()
        saved_cdt = self.cdt
        eval_pass, heur_u, heur_l, best_au, best_al, best_bu, best_bl, _ = self._optimize_dual_alphas(
            vid, rows, nodes, relu_nodes, steps=steps, warm_start=True
        )
        try:
            with torch.no_grad():
                base_l, base_u = eval_pass(heur_u, heur_l, torch.float64)
                base_l = base_l - base_l.abs() * 1e-6 - 1e-12
                base_u = base_u + base_u.abs() * 1e-6 + 1e-12
                ol, ou = eval_pass(best_au, best_al, torch.float64, best_bu, best_bl)
                ol = ol - ol.abs() * 1e-6 - 1e-12
                ou = ou + ou.abs() * 1e-6 + 1e-12
                if has_splits and bool((ol > ou + 1e-7).any()):
                    self.infeasible = True
                cand_l = torch.maximum(base_l, ol)
                cand_u = torch.minimum(base_u, ou)
                ok = cand_l <= cand_u
                best_l = torch.where(ok, cand_l, base_l)
                best_u = torch.where(ok, cand_u, base_u)
        finally:
            self.cdt = saved_cdt

        self.stats["alpha_crown_seconds"] += time.time() - t0
        return best_l, best_u

    # ---- Coupled (x, delta) Recursive Backward Pass over Matched Blocks ----

    def coupled_backward_bounds(
        self,
        vid,
        rows,
        kind: int = KD,
        *,
        window: Optional[int] = None,
        cur_unit=None,
        opt_steps: Optional[int] = None,
        use_x_coupling: bool = True,
    ):
        """Recursively propagate coupled `(x_k, delta_k)` linear bounds backward from `vid`
        to the first matched block (where `delta_0 = 0` and `x_0 in [l_0, u_0]`).

        Optimizes `(lam_u, lam_l, a_u, a_l, alpha)` via projected Adam on the exact 21-vertex
        coupled ReLU planes, then executes a final no-grad `float64` certification pass.
        """
        torch = _torch()
        k = self.k
        nodes, seen = self._ancestors(vid, window, cur_unit=cur_unit)
        steps = self.opt_steps if opt_steps is None else opt_steps

        # Identify unstable ReLUs on ancestor path & precompute 21-vertex polygons
        relu_meta: Dict[str, dict] = {}
        params: List[object] = []
        param_map: Dict[str, tuple] = {}
        for nid in nodes:
            n = k.nodes[nid]
            if n.op != "relu":
                continue
            inp = n.inputs[0]
            if inp is None or k.values[inp].kind == "const":
                continue
            l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
            ld, ud = self._arng_of(inp, kind)
            both_act = (l1 >= 0.0) & (l2 >= 0.0)
            both_dead = (u1 <= 0.0) & (u2 <= 0.0)
            uns = (~both_act) & (~both_dead) & torch.isfinite(l1) & torch.isfinite(u1) & torch.isfinite(l2) & torch.isfinite(u2)
            lam_u0, _, lam_l0, _ = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
            cz = self.c0[inp].double()
            cy = torch.relu(cz)
            # Value ReLU upper/lower slopes for x1 in [l1, u1]
            act_x = l1 >= 0.0
            ina_x = u1 <= 0.0
            uns_x = (~act_x) & (~ina_x) & torch.isfinite(l1) & torch.isfinite(u1)
            denom_x = torch.where(uns_x, (u1 - l1).clamp(min=1e-30), torch.ones_like(u1))
            v_lam = torch.where(act_x, torch.ones_like(u1),
                                torch.where(uns_x, u1 / denom_x, torch.zeros_like(u1)))
            v_mu = torch.where(uns_x, (-u1 * l1) / denom_x, torch.zeros_like(u1))
            v_dmu_u = (v_lam * cz + v_mu - cy).clamp(min=0.0)
            v_alp0 = torch.where(act_x, torch.ones_like(u1),
                                 torch.where(uns_x & ((l1 + u1) > 0), torch.ones_like(u1),
                                             torch.zeros_like(u1)))

            verts = _polygon_vertices_21(l1, u1, l2, u2, ld, ud) if bool(uns.any()) else None
            relu_meta[nid] = {
                "inp": inp, "l1": l1, "u1": u1, "l2": l2, "u2": u2, "ld": ld, "ud": ud,
                "both_act": both_act, "both_dead": both_dead, "uns": uns, "verts": verts,
                "cz": cz, "cy": cy, "act_x": act_x, "uns_x": uns_x,
                "v_lam": v_lam, "v_dmu_u": v_dmu_u,
            }
            if bool(uns.any()):
                lu_p = lam_u0.clone().detach().requires_grad_(True)
                ll_p = lam_l0.clone().detach().requires_grad_(True)
                # Scale coupling a_u, a_l relative to |delta| / (u1 - l1) for smooth gradients
                a_scale = (torch.maximum(ld.abs(), ud.abs()) / (u1 - l1).clamp(min=1e-6)).clamp(max=1.0)
                au_p = torch.zeros_like(l1, requires_grad=use_x_coupling)
                al_p = torch.zeros_like(l1, requires_grad=use_x_coupling)
                alp_p = v_alp0.clone().detach().requires_grad_(use_x_coupling)
                param_map[nid] = (lu_p, ll_p, au_p, al_p, alp_p, a_scale)
                params.extend([lu_p, ll_p])
                if use_x_coupling:
                    params.extend([au_p, al_p, alp_p])
            else:
                param_map[nid] = (lam_u0, lam_l0, torch.zeros_like(l1), torch.zeros_like(l1), v_alp0, torch.zeros_like(l1))

        if not params or steps <= 0:
            # No unstable ReLUs on path: exact linear backprop via neurodiff_backsub / backsub
            return self.neurodiff_backsub(vid, rows, kind, window=window, cur_unit=cur_unit)

        # Memory-safe chunking for large output layers (e.g. 1000-class ImageNet logits)
        biggest = max([int(np.prod(k.values[v].shape) or 1) for v in seen] + [int(np.prod(k.values[vid].shape) or 1)])
        max_chunk = max(1, min(int(rows.numel()), int(1.6e7 // max(1, biggest))))
        if rows.numel() > max_chunk:
            out_l = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
            out_u = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
            for s in range(0, rows.numel(), max_chunk):
                cl_s, cu_s = self.coupled_backward_bounds(
                    vid, rows[s:s + max_chunk], kind,
                    window=window, cur_unit=cur_unit,
                    opt_steps=steps, use_x_coupling=use_x_coupling,
                )
                out_l[s:s + max_chunk] = cl_s
                out_u[s:s + max_chunk] = cu_s
            return out_l, out_u

        t0 = time.time()
        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        Bn = int(rows.numel())
        eye = torch.zeros((Bn, numel), dtype=torch.float64, device=self.dev)
        eye[torch.arange(Bn, device=self.dev), rows] = 1.0
        eye_sh = eye.reshape((Bn,) + shape)
        saved_cdt = self.cdt

        # Determine which side's trajectory x represents (P1 for KD/KE2? Note: KD = P2 - P1 -> x = P1;
        # KE1 = P1 - F -> x = F; KE2 = P2 - F -> x = F)
        x_is_p1 = (kind == KD and not self.exact_ref)

        def _x_range(v):
            if x_is_p1:
                return self._only_side_range_any(v, 1)
            return self._exact_range_any(v)

        def eval_coupled(pmap: Dict[str, tuple], dtype):
            self.cdt = dtype
            # Four coupled backward sensitivity maps:
            #   Upper: bu + sum(lamU * delta + xU * (x - c0))
            #   Lower: bl + sum(lamL * delta + xL * (x - c0))
            lamU: Dict[str, object] = {vid: eye_sh.to(dtype)}
            lamL: Dict[str, object] = {vid: eye_sh.to(dtype)}
            xU: Dict[str, object] = {}
            xL: Dict[str, object] = {}
            bu = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            bl = torch.zeros(Bn, dtype=torch.float64, device=self.dev)

            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                has_lam = (o in lamU) or (o in lamL)
                has_x = (o in xU) or (o in xL)
                if not has_lam and not has_x:
                    continue
                lU = lamU.pop(o, None)
                lL = lamL.pop(o, None)
                aU = xU.pop(o, None)
                aL = xL.pop(o, None)

                # Local rounding discrepancy injection at unit boundary o
                I = self.inj.get(o)
                if I is not None:
                    Ik = I[kind].reshape(1, -1)
                    if lU is not None:
                        bu = bu + (lU.abs().double().reshape(Bn, -1) * Ik).sum(1)
                    if lL is not None:
                        bl = bl - (lL.abs().double().reshape(Bn, -1) * Ik).sum(1)
                    if aU is not None or aL is not None:
                        Ix = (I[KE1] + I[K64]).reshape(1, -1) if x_is_p1 else I[K64].reshape(1, -1)
                        if aU is not None:
                            bu = bu + (aU.abs().double().reshape(Bn, -1) * Ix).sum(1)
                        if aL is not None:
                            bl = bl - (aL.abs().double().reshape(Bn, -1) * Ix).sum(1)

                if n.op == "relu":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    rm = relu_meta[nid]
                    lu_p, ll_p, au_p, al_p, alp_p, a_sc = pmap[nid]
                    if rm["verts"] is not None:
                        lu_c = lu_p.clamp(0.0, 1.0)
                        ll_c = ll_p.clamp(0.0, 1.0)
                        au_c = (au_p * a_sc) if use_x_coupling else torch.zeros_like(au_p)
                        al_c = (al_p * a_sc) if use_x_coupling else torch.zeros_like(al_p)
                        au_e, lu_e, mu_u, al_e, ll_e, mu_l = coupled_relu_planes(
                            rm["l1"], rm["u1"], rm["l2"], rm["u2"], rm["ld"], rm["ud"],
                            au_c, lu_c, al_c, ll_c, vertices=rm["verts"],
                        )
                    else:
                        z0 = torch.zeros_like(rm["l1"])
                        o1 = torch.ones_like(rm["l1"])
                        au_e = al_e = mu_u = mu_l = z0
                        lu_e = ll_e = torch.where(rm["both_act"], o1, z0)

                    # Shift coupled intercepts to deviation coordinates x_dev = x - cz:
                    # a*x + lam*d + mu = a*(x - cz) + lam*d + (mu + a*cz)
                    cz = rm["cz"]
                    mu_u_dev = mu_u + au_e * cz
                    mu_l_dev = mu_l + al_e * cz

                    # 1) Backprop delta sensitivities (lU, lL) -> both lam_{inp} AND x_{inp}
                    if lU is not None:
                        lUp, lUn = lU.clamp(min=0), lU.clamp(max=0)
                        bu = bu + (lUp.double() * mu_u_dev + lUn.double() * mu_l_dev).reshape(Bn, -1).sum(1)
                        g_lam = lUp * lu_e.to(dtype) + lUn * ll_e.to(dtype)
                        lamU[inp] = lamU[inp] + g_lam if inp in lamU else g_lam
                        if use_x_coupling and bool(((au_e != 0) | (al_e != 0)).any()):
                            g_x = lUp * au_e.to(dtype) + lUn * al_e.to(dtype)
                            xU[inp] = xU[inp] + g_x if inp in xU else g_x
                    if lL is not None:
                        lLp, lLn = lL.clamp(min=0), lL.clamp(max=0)
                        bl = bl + (lLp.double() * mu_l_dev + lLn.double() * mu_u_dev).reshape(Bn, -1).sum(1)
                        g_lam = lLp * ll_e.to(dtype) + lLn * lu_e.to(dtype)
                        lamL[inp] = lamL[inp] + g_lam if inp in lamL else g_lam
                        if use_x_coupling and bool(((au_e != 0) | (al_e != 0)).any()):
                            g_x = lLp * al_e.to(dtype) + lLn * au_e.to(dtype)
                            xL[inp] = xL[inp] + g_x if inp in xL else g_x

                    # 2) Backprop existing x sensitivities (aU, aL) through ReLU via alpha-CROWN
                    if aU is not None or aL is not None:
                        v_lam = rm["v_lam"]
                        v_dmu_u = rm["v_dmu_u"]
                        alp_e = torch.where(rm["act_x"], torch.ones_like(cz),
                                            torch.where(rm["uns_x"], alp_p.clamp(0.0, 1.0),
                                                        torch.zeros_like(cz)))
                        v_dmu_l = (alp_e * cz - rm["cy"]).clamp(max=0.0)
                        vl_c, va_c = v_lam.to(dtype), alp_e.to(dtype)
                        if aU is not None:
                            aUp, aUn = aU.clamp(min=0), aU.clamp(max=0)
                            bu = bu + (aUp.double() * v_dmu_u + aUn.double() * v_dmu_l).reshape(Bn, -1).sum(1)
                            g_x = aUp * vl_c + aUn * va_c
                            xU[inp] = xU[inp] + g_x if inp in xU else g_x
                        if aL is not None:
                            aLp, aLn = aL.clamp(min=0), aL.clamp(max=0)
                            bl = bl + (aLp.double() * v_dmu_l + aLn.double() * v_dmu_u).reshape(Bn, -1).sum(1)
                            g_x = aLp * va_c + aLn * vl_c
                            xL[inp] = xL[inp] + g_x if inp in xL else g_x
                    continue

                # Non-ReLU op: exact adjoint for delta (via _diff_vjp + residual)
                R = self.residual(k, n)
                if R is not None:
                    Rk = R[kind].reshape(1, -1)
                    if lU is not None:
                        bu = bu + (lU.abs().double().reshape(Bn, -1) * Rk).sum(1)
                    if lL is not None:
                        bl = bl - (lL.abs().double().reshape(Bn, -1) * Rk).sum(1)
                if lU is not None:
                    for i, gi in zip(n.inputs, self._diff_vjp(k, n, lU)):
                        if i is not None and gi is not None:
                            lamU[i] = lamU[i] + gi if i in lamU else gi
                if lL is not None:
                    for i, gi in zip(n.inputs, self._diff_vjp(k, n, lL)):
                        if i is not None and gi is not None:
                            lamL[i] = lamL[i] + gi if i in lamL else gi

                # Propagate x sensitivities (aU, aL): exact for affine ops, DeepPoly for max_pool,
                # sound concretization fallback for any general nonlinear op.
                if aU is not None or aL is not None:
                    affine_ops = ("matmul", "conv", "batch_norm", "add", "sub", "neg",
                                  "avg_pool", "reduce_sum", "reduce_mean",
                                  "reshape", "permute", "broadcast_to", "slice", "pad", "concat", "cast")
                    is_const_mul = (n.op == "mul" and sum(
                        i is not None and k.values[i].kind != "const" for i in n.inputs) <= 1)
                    is_const_div = (n.op == "div" and n.inputs[1] is not None and k.values[n.inputs[1]].kind == "const")
                    if n.op in affine_ops or is_const_mul or is_const_div:
                        if aU is not None:
                            for i, gi in zip(n.inputs, self._diff_vjp(k, n, aU)):
                                if i is not None and gi is not None:
                                    xU[i] = xU[i] + gi if i in xU else gi
                        if aL is not None:
                            for i, gi in zip(n.inputs, self._diff_vjp(k, n, aL)):
                                if i is not None and gi is not None:
                                    xL[i] = xL[i] + gi if i in xL else gi
                    elif n.op == "max_pool" and n.inputs[0] is not None:
                        inp = n.inputs[0]
                        _, hi_in = _x_range(inp)
                        p_mp, k_mp, st_mp, dil_mp = self._pool_args(n.attrs)
                        u_max = torch.nn.functional.max_pool2d(
                            torch.nn.functional.pad(hi_in, p_mp, value=-math.inf),
                            k_mp, st_mp, 0, dil_mp, ceil_mode=n.attrs.get("ceil_mode", False))
                        unstable = self._max_unstable(k, n)
                        stable_c = (~unstable).to(dtype).unsqueeze(0)
                        y0 = self.c0[o].double()
                        d_mu_u = (u_max - y0).clamp(min=0.0) * unstable.double()
                        if aU is not None:
                            bu = bu + (aU.clamp(min=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                            c_u = aU.clamp(min=0) * stable_c + aU.clamp(max=0)
                            gU = self._max_pool_vjp_diff(k, n, c_u)
                            xU[inp] = xU[inp] + gU if inp in xU else gU
                        if aL is not None:
                            bl = bl + (aL.clamp(max=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                            c_l = aL.clamp(min=0) + aL.clamp(max=0) * stable_c
                            gL = self._max_pool_vjp_diff(k, n, c_l)
                            xL[inp] = xL[inp] + gL if inp in xL else gL
                    else:
                        # Soundly concretize aU*(x_o - c0_o) and aL*(x_o - c0_o) over x_o's certified range
                        lx_o, ux_o = _x_range(o)
                        co = self.c0[o].double()
                        dl_o, dh_o = (lx_o - co).clamp(max=0.0), (ux_o - co).clamp(min=0.0)
                        if aU is not None:
                            bu = bu + (aU.clamp(min=0).double() * dh_o + aU.clamp(max=0).double() * dl_o).reshape(Bn, -1).sum(1)
                        if aL is not None:
                            bl = bl + (aL.clamp(min=0).double() * dl_o + aL.clamp(max=0).double() * dh_o).reshape(Bn, -1).sum(1)

            # Base case (k = 0: shared inputs have delta_0 = 0 identically; any stop nodes use _arng_of)
            for v, lU in lamU.items():
                if self._bounds_of(v) is not None:
                    lv, hv = self._arng_of(v, kind)
                    bu = bu + (lU.clamp(min=0).double() * hv + lU.clamp(max=0).double() * lv).reshape(Bn, -1).sum(1)
            for v, lL in lamL.items():
                if self._bounds_of(v) is not None:
                    lv, hv = self._arng_of(v, kind)
                    bl = bl + (lL.clamp(min=0).double() * lv + lL.clamp(max=0).double() * hv).reshape(Bn, -1).sum(1)
            for v, aU in xU.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lx_v, ux_v = _x_range(v)
                    cv = self.c0[v].double()
                    dl_v, dh_v = (lx_v - cv).clamp(max=0.0), (ux_v - cv).clamp(min=0.0)
                    bu = bu + (aU.clamp(min=0).double() * dh_v + aU.clamp(max=0).double() * dl_v).reshape(Bn, -1).sum(1)
            for v, aL in xL.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lx_v, ux_v = _x_range(v)
                    cv = self.c0[v].double()
                    dl_v, dh_v = (lx_v - cv).clamp(max=0.0), (ux_v - cv).clamp(min=0.0)
                    bl = bl + (aL.clamp(min=0).double() * dl_v + aL.clamp(max=0).double() * dh_v).reshape(Bn, -1).sum(1)
            return bl, bu

        try:
            # Optimize in fast FP32 on GPU (64x faster conv_transpose2d), then certify
            # with ONE sound no-grad pass intersected with the step-0 (NeuroDiff) baseline.
            opt_dt = torch.float32 if self.cdt != torch.float64 else torch.float64
            opt = torch.optim.Adam(params, lr=0.1)
            best_loss = float("inf")
            best_pmap = {
                nid: tuple(t.detach().clone() for t in tup)
                for nid, tup in param_map.items()
            }
            with torch.no_grad():
                base_l, base_u = eval_coupled(best_pmap, torch.float64)
                base_l = base_l - base_l.abs() * 1e-6 - 1e-15
                base_u = base_u + base_u.abs() * 1e-6 + 1e-15
            with torch.enable_grad():
                for step in range(steps):
                    opt.zero_grad()
                    bl, bu = eval_coupled(param_map, opt_dt)
                    sym = torch.maximum(bu.clamp(min=0.0), (-bl).clamp(min=0.0))
                    loss = sym.max() + 0.1 * (bu.clamp(min=0.0) + (-bl).clamp(min=0.0)).mean()
                    val = float(loss.detach())
                    if math.isfinite(val) and val < best_loss:
                        best_loss = val
                        best_pmap = {
                            nid: tuple(t.detach().clone() for t in tup)
                            for nid, tup in param_map.items()
                        }
                    if step + 1 < steps:
                        if not loss.requires_grad:
                            break
                        loss.backward()
                        opt.step()
                        with torch.no_grad():
                            for nid, (lu_p, ll_p, au_p, al_p, alp_p, _) in param_map.items():
                                if relu_meta[nid]["verts"] is not None:
                                    lu_p.clamp_(0.0, 1.0)
                                    ll_p.clamp_(0.0, 1.0)
                                    if use_x_coupling:
                                        au_p.clamp_(-2.0, 2.0)
                                        al_p.clamp_(-2.0, 2.0)
                                        alp_p.clamp_(0.0, 1.0)
            with torch.no_grad():
                ol, ou = eval_coupled(best_pmap, torch.float64)
                ol = ol - ol.abs() * 1e-6 - 1e-15
                ou = ou + ou.abs() * 1e-6 + 1e-15
                fin = torch.isfinite(ol) & torch.isfinite(ou) & (ol <= ou)
                cand_l = torch.maximum(base_l, ol)
                cand_u = torch.minimum(base_u, ou)
                ok = fin & (cand_l <= cand_u)
                bl = torch.where(ok, cand_l, base_l)
                bu = torch.where(ok, cand_u, base_u)
        finally:
            self.cdt = saved_cdt

        self.stats["coupled_opt_seconds"] += time.time() - t0
        return bl, bu

    # ---- Batched Single-Kernel Multi-Channel Backward Pass (Optimization #3) ----

    def _batched_multi_backsub(
        self,
        vid,
        rows,
        *,
        do_backsub: bool = True,
        do_crown: bool = True,
        nd_kinds: Tuple[int, ...] = (),
        window=None,
        cur_unit=None,
        custom_alphas: Optional[Tuple[Dict[str, object], Dict[str, object]]] = None,
    ):
        """Fuse interval-Jacobian `backsub`, `crown_bounds`, and `neurodiff_backsub` for
        multiple error channels `(KE1, KE2, KD)` into a SINGLE backward graph traversal.

        At every linear/conv/BN/add/pool node, all active channels are stacked along the
        batch dimension `(S * Bn, *shape)` so cuDNN executes ONE `conv_transpose2d` /
        `matmul` kernel instead of up to 5 separate sweeps. Produces bounds mathematically
        identical to running each pass separately.
        """
        torch = _torch()
        k = self.k
        nodes, seen = self._ancestors(vid, window, cur_unit=cur_unit)

        # Filter nd_kinds to those that actually have an unstable ancestor ReLU or asym stop
        active_nd: List[int] = []
        if nd_kinds:
            for kind in nd_kinds:
                has_asym = any(v in self.arng[kind] for v in self._stops)
                has_uns = False
                if not has_asym:
                    for nid in nodes:
                        n = k.nodes[nid]
                        if n.op == "relu":
                            inp = n.inputs[0]
                            if inp is None or k.values[inp].kind == "const":
                                continue
                            l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                            both_st = ((l1 >= 0.0) & (l2 >= 0.0)) | ((u1 <= 0.0) & (u2 <= 0.0))
                            if not bool(both_st.all()):
                                has_uns = True
                                break
                if has_uns or has_asym:
                    active_nd.append(kind)

        # Zero-loss optimization when D == 0 across all ancestors: KE2's NeuroDiff backward
        # pass has bit-for-bit identical inputs, ranges, residuals, and injections as KE1.
        # Deduplicate KE2 from KE1 to save 2 full backward channels with zero tightness loss.
        ke2_mirrors_ke1 = False
        if KE1 in active_nd and KE2 in active_nd and KD not in active_nd:
            identical = True
            for v in seen:
                Bv = self._bounds_of(v)
                if Bv is not None and not bool(torch.equal(Bv[KE1], Bv[KE2])):
                    identical = False
                    break
                Iv = self.inj.get(v)
                if Iv is not None and not bool(torch.equal(Iv[KE1], Iv[KE2])):
                    identical = False
                    break
                a1 = self.arng[KE1].get(v)
                a2 = self.arng[KE2].get(v)
                if (a1 is None) != (a2 is None):
                    identical = False
                    break
                if a1 is not None and not (bool(torch.equal(a1[0], a2[0])) and bool(torch.equal(a1[1], a2[1]))):
                    identical = False
                    break
            if identical:
                for nid in nodes:
                    R = self.residual(k, k.nodes[nid])
                    if R is not None and not bool(torch.equal(R[KE1], R[KE2])):
                        identical = False
                        break
            if identical:
                active_nd = [kk for kk in active_nd if kk != KE2]
                ke2_mirrors_ke1 = True
                self.stats["ke2_mirrored_passes"] += 1

        # Assign slice indices inside the stacked tensor of shape (S, Bn, *shape)
        do_crown_alpha = bool(do_crown and custom_alphas is not None)
        slot = 0
        idx_bs = None
        if do_backsub:
            idx_bs = slot
            slot += 1
        idx_cr = None
        if do_crown:
            idx_cr = (slot, slot + 1)
            slot += 2
        idx_cr_a = None
        if do_crown_alpha:
            idx_cr_a = (slot, slot + 1)
            slot += 2
        idx_nd: Dict[int, Tuple[int, int]] = {}
        for kind in active_nd:
            idx_nd[kind] = (slot, slot + 1)
            slot += 2
        S = slot
        if S == 0:
            return None, None, {}

        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        biggest = max([int(np.prod(k.values[v].shape) or 1) for v in seen] + [numel])
        # Target ~1.5 GB per stacked (S, Bn, *shape) tensor so peak VRAM stays ~15-22 GB
        # (well below 48 GB -> zero CUDA allocator thrashing, while keeping chunk count low for 95%+ GPU util).
        mem_cap = min(float(getattr(self.cfg, "backsub_memory", 4e9)) / 10.0, 1.5e9)
        budget = self.max_rows or max(1, int(mem_cap // max(1, biggest * 4 * S)))
        cdt = self.cdt
        tau_r = self.TAU_SMALL if cdt != torch.float64 else 0.0

        # Precompute node-level ReLU planes & max_pool metadata ONCE outside the chunk loop!
        relu_cache: Dict[str, dict] = {}
        mp_cache: Dict[str, dict] = {}
        for nid in nodes:
            n = k.nodes[nid]
            o = n.outputs[0]
            if n.op == "relu":
                inp = n.inputs[0]
                if inp is None or k.values[inp].kind == "const":
                    continue
                entry: Dict[str, object] = {
                    "inp": inp,
                    "b_in": self._inb(k, n, 0) if tau_r else None,
                }
                if do_backsub:
                    entry["R"] = self.residual(k, n)
                    entry["m_c"] = self._jac(k, n)["m"].to(cdt)
                if do_crown:
                    lo, hi = self._exact_range_any(inp)
                    cz = self.c0[inp].double()
                    cy = torch.relu(cz)
                    act = lo >= 0
                    ina = hi <= 0
                    uns = (~act) & (~ina)
                    fin = torch.isfinite(lo) & torch.isfinite(hi)
                    uns_f = uns & fin
                    denom = torch.where(uns_f, (hi - lo).clamp(min=1e-30), torch.ones_like(hi))
                    lam = torch.where(
                        act, torch.ones_like(hi),
                        torch.where(uns_f, hi / denom,
                                    torch.where(uns, torch.ones_like(hi), torch.zeros_like(hi))),
                    )
                    mu = torch.where(uns_f, (-hi * lo) / denom, torch.zeros_like(hi))
                    alp_h = torch.where(
                        act, torch.ones_like(hi),
                        torch.where(uns_f & ((lo + hi) > 0), torch.ones_like(hi), torch.zeros_like(hi)),
                    )
                    d_mu_u = (lam * cz + mu - cy).clamp(min=0.0)
                    neg_d_mu_lh = (-(alp_h * cz - cy).clamp(max=0.0))
                    lam_c = lam.to(cdt)
                    d_mu_u_r = d_mu_u.reshape(1, -1)
                    has_u = bool(d_mu_u.any())
                    entry["cr"] = (
                        lam_c,
                        alp_h.to(cdt),
                        alp_h.to(cdt),
                        d_mu_u_r,
                        neg_d_mu_lh.reshape(1, -1),
                        neg_d_mu_lh.reshape(1, -1),
                        has_u,
                        bool(neg_d_mu_lh.any()),
                        bool(neg_d_mu_lh.any()),
                    )
                    if do_crown_alpha:
                        if nid in custom_alphas[0]:
                            au_c = custom_alphas[0][nid].to(device=hi.device, dtype=hi.dtype).clamp(0.0, 1.0)
                            al_c = custom_alphas[1][nid].to(device=hi.device, dtype=hi.dtype).clamp(0.0, 1.0)
                            alp_u = torch.where(act, torch.ones_like(hi),
                                                torch.where(uns_f, au_c, torch.zeros_like(hi)))
                            alp_l = torch.where(act, torch.ones_like(hi),
                                                torch.where(uns_f, al_c, torch.zeros_like(hi)))
                            neg_d_mu_lu = (-(alp_u * cz - cy).clamp(max=0.0))
                            neg_d_mu_ll = (-(alp_l * cz - cy).clamp(max=0.0))
                            entry["cr_a"] = (
                                lam_c,
                                alp_u.to(cdt),
                                alp_l.to(cdt),
                                d_mu_u_r,
                                neg_d_mu_lu.reshape(1, -1),
                                neg_d_mu_ll.reshape(1, -1),
                                has_u,
                                bool(neg_d_mu_lu.any()),
                                bool(neg_d_mu_ll.any()),
                            )
                        else:
                            entry["cr_a"] = entry["cr"]
                nd_ent = {}
                for kind in active_nd:
                    l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                    ld, ud = self._arng_of(inp, kind)
                    lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                    fin_mu = bool(torch.isfinite(mu_u).all() and torch.isfinite(mu_l).all())
                    fast_ok = fin_mu and bool((mu_u >= 0.0).all() and (mu_l <= 0.0).all())
                    nd_ent[kind] = (
                        lam_u.to(cdt),
                        lam_l.to(cdt),
                        mu_u.reshape(1, -1) if fast_ok else mu_u,
                        (-mu_l).reshape(1, -1) if fast_ok else mu_l,
                        fast_ok,
                        fin_mu,
                    )
                entry["nd"] = nd_ent
                relu_cache[nid] = entry
            elif n.op == "max_pool" and n.inputs[0] is not None and k.values[n.inputs[0]].kind != "const" \
                    and len(k.values[n.inputs[0]].shape) == 4:
                inp = n.inputs[0]
                unstable = self._max_unstable(k, n)
                stable_c = (~unstable).to(cdt).unsqueeze(0)
                R = self.residual(k, n)
                cr_mp = None
                if do_crown:
                    _, hi_in = self._exact_range_any(inp)
                    p_mp, k_mp, st_mp, dil_mp = self._pool_args(n.attrs)
                    u_max = torch.nn.functional.max_pool2d(
                        torch.nn.functional.pad(hi_in, p_mp, value=-math.inf),
                        k_mp, st_mp, 0, dil_mp, ceil_mode=n.attrs.get("ceil_mode", False),
                    )
                    if bool(torch.isfinite(u_max).all()):
                        y0 = self.c0[o].double()
                        d_mu_u = (u_max - y0).clamp(min=0.0) * unstable.double()
                        cr_mp = (True, d_mu_u.reshape(1, -1), bool(d_mu_u.any()))
                    else:
                        cr_mp = (False, None, False)
                mp_cache[nid] = {"inp": inp, "stable_c": stable_c, "R": R, "cr": cr_mp}

        Nrows = int(rows.numel())
        out_bs = torch.zeros((5, Nrows), dtype=torch.float64, device=self.dev) if do_backsub else None
        out_cr_l = torch.empty(Nrows, dtype=torch.float64, device=self.dev) if do_crown else None
        out_cr_u = torch.empty(Nrows, dtype=torch.float64, device=self.dev) if do_crown else None
        c0_rows = self.c0[vid].double().reshape(-1)[rows] if do_crown else None
        out_nd: Dict[int, Tuple[object, object]] = {
            kind: (
                torch.empty(Nrows, dtype=torch.float64, device=self.dev),
                torch.empty(Nrows, dtype=torch.float64, device=self.dev),
            )
            for kind in active_nd
        }

        def _pos_dot(v_row, m_pos):
            # v_row: (1, N) float64 >= 0; m_pos: (Bn, N) cdt >= 0
            # Exact FP64 GEMV (zero FP32 gamma_n inflation; guarantees strict dominance <= backsub).
            return (v_row @ m_pos.double().T)[0]

        for s in range(0, Nrows, budget):
            r = rows[s:s + budget]
            Bn = int(r.numel())
            eye = torch.zeros((Bn, numel), dtype=cdt, device=self.dev)
            eye[torch.arange(Bn, device=self.dev), r] = 1
            eye_sh = eye.reshape((Bn,) + shape)
            C: Dict[str, object] = {
                vid: eye_sh.unsqueeze(0).expand((S, Bn) + shape).clone()
            }

            acc_bs = torch.zeros((5, Bn), dtype=torch.float64, device=self.dev) if do_backsub else None
            bu_cr = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if do_crown else None
            bl_cr = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if do_crown else None
            bu_cr_a = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if do_crown_alpha else None
            bl_cr_a = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if do_crown_alpha else None
            cr_lanes = (
                ([(idx_cr, "cr", bu_cr, bl_cr)] if do_crown else [])
                + ([(idx_cr_a, "cr_a", bu_cr_a, bl_cr_a)] if do_crown_alpha else [])
            )
            bu_nd = {kind: torch.zeros(Bn, dtype=torch.float64, device=self.dev) for kind in active_nd}
            bl_nd = {kind: torch.zeros(Bn, dtype=torch.float64, device=self.dev) for kind in active_nd}

            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                if o not in C:
                    continue
                A = C.pop(o)  # (S, Bn, *o_shape)
                o_shape = A.shape[2:]

                # 1) Local rounding injection at unit boundary o
                I = self.inj.get(o)
                if I is not None:
                    if do_backsub:
                        t_ = self._dot(I.reshape(5, -1), A[idx_bs].abs().reshape(Bn, -1).T)
                        acc_bs += t_
                        self._contrib["injection"] += float(t_[KD].max())
                    for kind in active_nd:
                        ku, kl = idx_nd[kind]
                        Ik = I[kind].reshape(1, -1)
                        both_w = A[ku:kl + 1].abs().reshape(2 * Bn, -1).T
                        d_both = self._dot(Ik, both_w)[0]
                        bu_nd[kind] += d_both[:Bn]
                        bl_nd[kind] -= d_both[Bn:]

                # 2) ReLU: hoisted planes + fast cuBLAS GEMM (`_dot`) intercept accumulation
                if n.op == "relu":
                    re = relu_cache.get(nid)
                    if re is None:
                        continue
                    inp = re["inp"]
                    G = torch.empty_like(A)
                    if do_backsub:
                        R = re["R"]
                        if R is not None:
                            t_ = self._dot(R.reshape(5, -1), A[idx_bs].abs().reshape(Bn, -1).T)
                            acc_bs += t_
                            self._contrib["residual:relu"] += float(t_[KD].max())
                        G[idx_bs] = A[idx_bs] * re["m_c"]
                    b_in = re["b_in"]
                    for (cu_i, cl_i), cr_key, bu_c, bl_c in cr_lanes:
                        lam_c, alp_uc, alp_lc, d_mu_u_r, neg_d_mu_lu_r, neg_d_mu_ll_r, has_u, has_lu, has_ll = re[cr_key]
                        aU, aL = A[cu_i], A[cl_i]
                        aUp, aUn = aU.clamp(min=0), aU.clamp(max=0)
                        aLp, aLn = aL.clamp(min=0), aL.clamp(max=0)
                        if has_u:
                            bu_c += _pos_dot(d_mu_u_r, aUp.reshape(Bn, -1))
                            bl_c -= _pos_dot(d_mu_u_r, (-aLn).reshape(Bn, -1))
                        if has_lu:
                            bu_c += _pos_dot(neg_d_mu_lu_r, (-aUn).reshape(Bn, -1))
                        if has_ll:
                            bl_c -= _pos_dot(neg_d_mu_ll_r, aLp.reshape(Bn, -1))
                        if tau_r and b_in is not None:
                            d_both = self._dot(b_in[KV].reshape(1, -1), A[cu_i:cl_i + 1].abs().reshape(2 * Bn, -1).T)[0]
                            bu_c += tau_r * d_both[:Bn]
                            bl_c -= tau_r * d_both[Bn:]
                        G[cu_i] = aUp * lam_c + aUn * alp_uc
                        G[cl_i] = aLp * alp_lc + aLn * lam_c
                    nd_ent = re["nd"]
                    for kind in active_nd:
                        ku, kl = idx_nd[kind]
                        lu_c, ll_c, mu_u_v, mu_l_v, fast_ok, fin_mu = nd_ent[kind]
                        aU, aL = A[ku], A[kl]
                        aUp, aUn = aU.clamp(min=0), aU.clamp(max=0)
                        aLp, aLn = aL.clamp(min=0), aL.clamp(max=0)
                        if fast_ok:
                            bu_nd[kind] += (
                                _pos_dot(mu_u_v, aUp.reshape(Bn, -1))
                                + _pos_dot(mu_l_v, (-aUn).reshape(Bn, -1))
                            )
                            bl_nd[kind] -= (
                                _pos_dot(mu_l_v, aLp.reshape(Bn, -1))
                                + _pos_dot(mu_u_v, (-aLn).reshape(Bn, -1))
                            )
                        elif fin_mu:
                            bu_nd[kind] += (aUp.double() * mu_u_v + aUn.double() * mu_l_v).reshape(Bn, -1).sum(1)
                            bl_nd[kind] += (aLp.double() * mu_l_v + aLn.double() * mu_u_v).reshape(Bn, -1).sum(1)
                        else:
                            tp = torch.where(aUp > 0, aUp.double() * mu_u_v, torch.zeros_like(aUp, dtype=torch.float64))
                            tn = torch.where(aUn < 0, aUn.double() * mu_l_v, torch.zeros_like(aUn, dtype=torch.float64))
                            bu_nd[kind] += (tp + tn).reshape(Bn, -1).sum(1)
                            tp2 = torch.where(aLp > 0, aLp.double() * mu_l_v, torch.zeros_like(aLp, dtype=torch.float64))
                            tn2 = torch.where(aLn < 0, aLn.double() * mu_u_v, torch.zeros_like(aLn, dtype=torch.float64))
                            bl_nd[kind] += (tp2 + tn2).reshape(Bn, -1).sum(1)
                        if tau_r and b_in is not None:
                            d_both = self._dot(b_in[kind].reshape(1, -1), A[ku:kl + 1].abs().reshape(2 * Bn, -1).T)[0]
                            bu_nd[kind] += tau_r * d_both[:Bn]
                            bl_nd[kind] -= tau_r * d_both[Bn:]
                        G[ku] = aUp * lu_c + aUn * ll_c
                        G[kl] = aLp * ll_c + aLn * lu_c
                    C[inp] = C[inp] + G if inp in C else G
                    continue

                # 3) max_pool2d: hoisted metadata + single batched scatter_add for all S channels
                mp = mp_cache.get(nid)
                if mp is not None:
                    inp = mp["inp"]
                    stable_c = mp["stable_c"]
                    R = mp["R"]
                    c_stack = torch.empty_like(A)
                    if do_backsub:
                        if R is not None:
                            t_ = self._dot(R.reshape(5, -1), A[idx_bs].abs().reshape(Bn, -1).T)
                            acc_bs += t_
                            self._contrib["residual:max_pool"] += float(t_[KD].max())
                        c_stack[idx_bs] = A[idx_bs] * stable_c
                    for (cu_i, cl_i), _, bu_c, bl_c in cr_lanes:
                        aU, aL = A[cu_i], A[cl_i]
                        fin_u, d_mu_u_r, has_u = mp["cr"]
                        if fin_u:
                            if has_u:
                                bu_c += _pos_dot(d_mu_u_r, aU.clamp(min=0).reshape(Bn, -1))
                                bl_c -= _pos_dot(d_mu_u_r, (-aL.clamp(max=0)).reshape(Bn, -1))
                            c_stack[cu_i] = aU.clamp(min=0) * stable_c + aU.clamp(max=0)
                            c_stack[cl_i] = aL.clamp(min=0) + aL.clamp(max=0) * stable_c
                        else:
                            if R is not None:
                                d_both = self._dot(R[KV].reshape(1, -1), A[cu_i:cl_i + 1].abs().reshape(2 * Bn, -1).T)[0]
                                bu_c += d_both[:Bn]
                                bl_c -= d_both[Bn:]
                            c_stack[cu_i] = aU * stable_c
                            c_stack[cl_i] = aL * stable_c
                    for kind in active_nd:
                        ku, kl = idx_nd[kind]
                        if R is not None:
                            d_both = self._dot(R[kind].reshape(1, -1), A[ku:kl + 1].abs().reshape(2 * Bn, -1).T)[0]
                            bu_nd[kind] += d_both[:Bn]
                            bl_nd[kind] -= d_both[Bn:]
                        c_stack[ku] = A[ku] * stable_c
                        c_stack[kl] = A[kl] * stable_c
                    g_all = self._max_pool_vjp_diff(k, n, c_stack.reshape((S * Bn,) + o_shape))
                    g_s = g_all.reshape((S, Bn) + g_all.shape[1:])
                    C[inp] = C[inp] + g_s if inp in C else g_s
                    continue

                # 4) All other ops (conv, matmul, BN, add, avg_pool, ...): ONE batched pvjp GPU call!
                R = self.residual(k, n)
                if R is not None:
                    if do_backsub:
                        t_ = self._dot(R.reshape(5, -1), A[idx_bs].abs().reshape(Bn, -1).T)
                        acc_bs += t_
                        self._contrib[f"residual:{n.op}"] += float(t_[KD].max())
                    for (cu_i, cl_i), _, bu_c, bl_c in cr_lanes:
                        d_both = self._dot(R[KV].reshape(1, -1), A[cu_i:cl_i + 1].abs().reshape(2 * Bn, -1).T)[0]
                        bu_c += d_both[:Bn]
                        bl_c -= d_both[Bn:]
                    for kind in active_nd:
                        ku, kl = idx_nd[kind]
                        d_both = self._dot(R[kind].reshape(1, -1), A[ku:kl + 1].abs().reshape(2 * Bn, -1).T)[0]
                        bu_nd[kind] += d_both[:Bn]
                        bl_nd[kind] -= d_both[Bn:]

                A_flat = A.reshape((S * Bn,) + o_shape)
                for i, gi in zip(n.inputs, self.pvjp(k, n, A_flat)):
                    if i is None or gi is None:
                        continue
                    gi_s = gi.reshape((S, Bn) + gi.shape[1:])
                    C[i] = C[i] + gi_s if i in C else gi_s

            # Base case: concretize remaining sensitivity tensors using fast `_dot` GEMM
            for v, A in C.items():
                Bv = self._bounds_of(v)
                if Bv is None:
                    continue
                if do_backsub:
                    acc_bs += self._dot(Bv.reshape(5, -1), A[idx_bs].abs().reshape(Bn, -1).T)
                if cr_lanes and v in self.c0:
                    lv, hv = self._exact_range_any(v)
                    cv = self.c0[v].double()
                    neg_dl = (-(lv - cv).clamp(max=0.0)).reshape(1, -1)
                    dh = (hv - cv).clamp(min=0.0).reshape(1, -1)
                    for (cu_i, cl_i), _, bu_c, bl_c in cr_lanes:
                        aU, aL = A[cu_i], A[cl_i]
                        bu_c += (
                            _pos_dot(dh, aU.clamp(min=0).reshape(Bn, -1))
                            + _pos_dot(neg_dl, (-aU.clamp(max=0)).reshape(Bn, -1))
                        )
                        bl_c -= (
                            _pos_dot(neg_dl, aL.clamp(min=0).reshape(Bn, -1))
                            + _pos_dot(dh, (-aL.clamp(max=0)).reshape(Bn, -1))
                        )
                for kind in active_nd:
                    ku, kl = idx_nd[kind]
                    lv, hv = self._arng_of(v, kind)
                    aU, aL = A[ku], A[kl]
                    if bool(torch.isfinite(lv).all() and torch.isfinite(hv).all() and (lv <= 0.0).all() and (hv >= 0.0).all()):
                        neg_lv = (-lv).reshape(1, -1)
                        hv_r = hv.reshape(1, -1)
                        bu_nd[kind] += (
                            _pos_dot(hv_r, aU.clamp(min=0).reshape(Bn, -1))
                            + _pos_dot(neg_lv, (-aU.clamp(max=0)).reshape(Bn, -1))
                        )
                        bl_nd[kind] -= (
                            _pos_dot(neg_lv, aL.clamp(min=0).reshape(Bn, -1))
                            + _pos_dot(hv_r, (-aL.clamp(max=0)).reshape(Bn, -1))
                        )
                    else:
                        bu_nd[kind] += (aU.clamp(min=0).double() * hv + aU.clamp(max=0).double() * lv).reshape(Bn, -1).sum(1)
                        bl_nd[kind] += (aL.clamp(min=0).double() * lv + aL.clamp(max=0).double() * hv).reshape(Bn, -1).sum(1)

            if do_backsub:
                out_bs[:, s:s + Bn] = acc_bs * (1.0 + 1e-6)
            if do_crown:
                cl_h = c0_rows[s:s + Bn] + bl_cr
                cu_h = c0_rows[s:s + Bn] + bu_cr
                cl_h = cl_h - cl_h.abs() * 1e-6 - 1e-12
                cu_h = cu_h + cu_h.abs() * 1e-6 + 1e-12
                if do_crown_alpha:
                    cl_a = c0_rows[s:s + Bn] + bl_cr_a
                    cu_a = c0_rows[s:s + Bn] + bu_cr_a
                    cl_a = cl_a - cl_a.abs() * 1e-6 - 1e-12
                    cu_a = cu_a + cu_a.abs() * 1e-6 + 1e-12
                    cand_l = torch.maximum(cl_h, cl_a)
                    cand_u = torch.minimum(cu_h, cu_a)
                    ok = cand_l <= cand_u
                    out_cr_l[s:s + Bn] = torch.where(ok, cand_l, cl_h)
                    out_cr_u[s:s + Bn] = torch.where(ok, cand_u, cu_h)
                else:
                    out_cr_l[s:s + Bn] = cl_h
                    out_cr_u[s:s + Bn] = cu_h
            for kind in active_nd:
                ol, ou = out_nd[kind]
                ol[s:s + Bn] = bl_nd[kind] - bl_nd[kind].abs() * 1e-6 - 1e-15
                ou[s:s + Bn] = bu_nd[kind] + bu_nd[kind].abs() * 1e-6 + 1e-15

        if ke2_mirrors_ke1 and KE1 in out_nd:
            out_nd[KE2] = (out_nd[KE1][0].clone(), out_nd[KE1][1].clone())

        cr_res = (out_cr_l, out_cr_u) if do_crown else None
        return out_bs, cr_res, out_nd

    # ---- Override _tighten & _tighten_rows (Optimizations #1 & #3) ----

    def _tighten(self, vid, B, final):
        torch = _torch()
        c0 = self.c0[vid].double()
        c = c0.abs()
        loose = (B[KV] + B[KE1].maximum(B[KE2])) > self.tol * c
        if final:
            rows = torch.arange(B[0].numel(), device=self.dev)
            return self._tighten_rows_block(vid, B, rows, window=None, final=True, clear_contrib=True)

        win = self.window or (self.inter_window if (B[0].numel() > 2048 and self.inter_window > 0) else None)
        feeds_relu = vid in self._feeds_relu
        feeds_other_nl = vid in self._feeds_other_nl
        feeds_mix = vid in self._feeds_mixing

        # Optimization #1 (zero-loss): for pure pre-ReLU tensors (feeding ONLY ReLU),
        # skip provably dead neurons (c0 + rad <= 0): their ReLU output is identically 0
        # with zero range and zero error, so tightening them has zero effect downstream.
        if feeds_relu and not feeds_other_nl and not feeds_mix:
            rad = B[KV] + B[K64] + B[KE1].maximum(B[KE2])
            alive = (c0 + rad) > 0.0
            rows = (loose & alive).reshape(-1).nonzero().reshape(-1)
            if rows.numel() == 0:
                self.stats["skipped_inter_tensors"] += 1
                return B
            return self._tighten_rows_block(vid, B, rows, window=win, final=False, clear_contrib=True)

        rows = loose.reshape(-1).nonzero().reshape(-1)
        if rows.numel() == 0:
            return B
        return self._tighten_rows_block(vid, B, rows, window=win, final=False, clear_contrib=True)

    def _tighten_rows(self, vid, B, rows, window=None, cur_unit=None, clear_contrib=False):
        """Override `BacksubAnalyzer._tighten_rows` (used for unit-internal pre-ReLU tensors
        inside fused TVM units) so they also use the batched single-kernel backward pass."""
        return self._tighten_rows_block(
            vid, B, rows, window=window, cur_unit=cur_unit, final=False, clear_contrib=clear_contrib
        )

    def _tighten_rows_block(
        self,
        vid,
        B,
        rows,
        window=None,
        cur_unit=None,
        final: bool = False,
        clear_contrib: bool = False,
        crown_only: bool = False,
    ):
        torch = _torch()
        if clear_contrib:
            self._contrib.clear()
        t0 = time.time()
        shp = B.shape[1:]
        flat = B.reshape(5, -1).clone()
        numel_layer = int(np.prod(shp)) if shp else 1

        has_v = bool((flat[KV, rows] > 0).any())
        use_alpha = (
            has_v
            and (final or numel_layer <= 256)
            and rows.numel() <= 256
            and self.alpha_steps > 0
        )
        do_crown_batched = has_v and not use_alpha

        if crown_only:
            do_bs = False
            kinds_to_run: Tuple[int, ...] = ()
        else:
            do_bs = True
            cand_kinds = (KE2,) if self.exact_ref else (KE1, KE2, KD)
            kinds_to_run = tuple(k_ for k_ in cand_kinds if bool((flat[k_, rows] > 0).any()))

        # 1. Alpha/Beta-CROWN for compact layers / outputs when applicable
        if use_alpha:
            cl, cu = self.alpha_crown_bounds(vid, rows, window=window, cur_unit=cur_unit,
                                             steps=self.alpha_steps)
            c0_flat = self.c0[vid].double().reshape(-1)[rows]
            rl, rh = self.rng[vid]
            rl_f, rh_f = rl.reshape(-1).clone(), rh.reshape(-1).clone()
            rl_f[rows] = torch.maximum(rl_f[rows], cl)
            rh_f[rows] = torch.minimum(rh_f[rows], cu)
            if vid not in self._split_inputs:
                rl_f[rows] = torch.minimum(rl_f[rows], c0_flat)
                rh_f[rows] = torch.maximum(rh_f[rows], c0_flat)
            rl_new, rh_new = self._apply_split_clamp(vid, rl_f.reshape(rl.shape), rh_f.reshape(rh.shape))
            self.rng[vid] = (rl_new, rh_new)
            v_crown = torch.maximum(rh_new.reshape(-1)[rows] - c0_flat, c0_flat - rl_new.reshape(-1)[rows]).clamp(min=0.0)
            flat[KV, rows] = torch.minimum(flat[KV, rows], v_crown)

        # 2. Batched single-kernel pass for (Shared-Alpha) CROWN + interval-Jacobian backsub + NeuroDiff
        if not self.prob:
            custom_alphas = None
            if do_crown_batched and self.alpha_steps > 0 and self.shared_alpha_rows > 0:
                eff_opt_rows = max(self.shared_alpha_rows, 128) if numel_layer <= 4096 else self.shared_alpha_rows
                custom_alphas = self.optimize_shared_alphas(
                    vid, rows, flat[KV], shp,
                    window=window, cur_unit=cur_unit,
                    steps=self.alpha_steps, max_opt_rows=eff_opt_rows,
                )
            bs_res, cr_res, nd_map = self._batched_multi_backsub(
                vid, rows,
                do_backsub=do_bs,
                do_crown=do_crown_batched,
                nd_kinds=kinds_to_run,
                window=window,
                cur_unit=cur_unit,
                custom_alphas=custom_alphas,
            )
            if cr_res is not None:
                cl, cu = cr_res
                c0_flat = self.c0[vid].double().reshape(-1)[rows]
                rl, rh = self.rng[vid]
                rl_f, rh_f = rl.reshape(-1).clone(), rh.reshape(-1).clone()
                rl_f[rows] = torch.maximum(rl_f[rows], cl)
                rh_f[rows] = torch.minimum(rh_f[rows], cu)
                if vid not in self._split_inputs:
                    rl_f[rows] = torch.minimum(rl_f[rows], c0_flat)
                    rh_f[rows] = torch.maximum(rh_f[rows], c0_flat)
                rl_new, rh_new = self._apply_split_clamp(vid, rl_f.reshape(rl.shape), rh_f.reshape(rh.shape))
                self.rng[vid] = (rl_new, rh_new)
                v_crown = torch.maximum(rh_new.reshape(-1)[rows] - c0_flat, c0_flat - rl_new.reshape(-1)[rows]).clamp(min=0.0)
                flat[KV, rows] = torch.minimum(flat[KV, rows], v_crown)
            if bs_res is not None:
                flat[:, rows] = torch.minimum(flat[:, rows], bs_res)
                flat[KD, rows] = torch.minimum(flat[KD, rows], flat[KE1, rows] + flat[KE2, rows])
            for kind, (nl, nu) in nd_map.items():
                bk = flat[kind].reshape(shp)
                ar = self.arng[kind].get(vid)
                alo = torch.maximum(ar[0], -bk) if ar is not None else -bk
                ahi = torch.minimum(ar[1], bk) if ar is not None else bk
                alo_f = alo.reshape(-1).clone()
                ahi_f = ahi.reshape(-1).clone()
                lo_n = torch.maximum(alo_f[rows], nl)
                hi_n = torch.minimum(ahi_f[rows], nu)
                ok = lo_n <= hi_n
                alo_f[rows] = torch.where(ok, lo_n, alo_f[rows])
                ahi_f[rows] = torch.where(ok, hi_n, ahi_f[rows])
                self.arng[kind][vid] = (alo_f.reshape(shp), ahi_f.reshape(shp))
                nd_mag = torch.maximum(alo_f[rows].abs(), ahi_f[rows].abs())
                flat[kind, rows] = torch.minimum(flat[kind, rows], nd_mag)
        else:
            # Probabilistic fallback: reuse parent sequential passes
            if do_crown_batched:
                cl, cu = self.crown_bounds(vid, rows, window=window, cur_unit=cur_unit)
                c0_flat = self.c0[vid].double().reshape(-1)[rows]
                rl, rh = self.rng[vid]
                rl_f, rh_f = rl.reshape(-1).clone(), rh.reshape(-1).clone()
                rl_f[rows] = torch.maximum(rl_f[rows], cl)
                rh_f[rows] = torch.minimum(rh_f[rows], cu)
                rl_f[rows] = torch.minimum(rl_f[rows], c0_flat)
                rh_f[rows] = torch.maximum(rh_f[rows], c0_flat)
                self.rng[vid] = (rl_f.reshape(rl.shape), rh_f.reshape(rh.shape))
                v_crown = torch.maximum(rh_f[rows] - c0_flat, c0_flat - rl_f[rows])
                flat[KV, rows] = torch.minimum(flat[KV, rows], v_crown)
            if do_bs:
                bs = self.backsub(vid, rows, window=window, cur_unit=cur_unit)
                flat[:, rows] = torch.minimum(flat[:, rows], bs)
                flat[KD, rows] = torch.minimum(flat[KD, rows], flat[KE1, rows] + flat[KE2, rows])
            for kind in kinds_to_run:
                nd = self.neurodiff_backsub(vid, rows, kind, window=window, cur_unit=cur_unit)
                if nd is not None:
                    nl, nu = nd
                    bk = flat[kind].reshape(shp)
                    ar = self.arng[kind].get(vid)
                    alo = torch.maximum(ar[0], -bk) if ar is not None else -bk
                    ahi = torch.minimum(ar[1], bk) if ar is not None else bk
                    alo_f = alo.reshape(-1).clone()
                    ahi_f = ahi.reshape(-1).clone()
                    lo_n = torch.maximum(alo_f[rows], nl)
                    hi_n = torch.minimum(ahi_f[rows], nu)
                    ok = lo_n <= hi_n
                    alo_f[rows] = torch.where(ok, lo_n, alo_f[rows])
                    ahi_f[rows] = torch.where(ok, hi_n, ahi_f[rows])
                    self.arng[kind][vid] = (alo_f.reshape(shp), ahi_f.reshape(shp))
                    nd_mag = torch.maximum(alo_f[rows].abs(), ahi_f[rows].abs())
                    flat[kind, rows] = torch.minimum(flat[kind, rows], nd_mag)

        # 3. Coupled (x, delta) optimized backward refinement on final outputs (or compact blocks)
        if not crown_only and not self.prob and self.opt_steps > 0 and (final or numel_layer <= 256):
            for kind in kinds_to_run:
                if kind not in (KD, KE2) or not bool((flat[kind, rows] > 0).any()):
                    continue
                if rows.numel() <= 64:
                    opt_rows = rows
                else:
                    # Optimize the top-32 worst-bound rows that determine max_i D_i
                    _, top_idx = torch.topk(flat[kind, rows], min(32, int(rows.numel())), largest=True)
                    opt_rows = rows[top_idx]
                cnd = self.coupled_backward_bounds(
                    vid, opt_rows, kind, window=window, cur_unit=cur_unit,
                    opt_steps=(self.opt_steps if final else max(8, self.opt_steps // 2)),
                    use_x_coupling=True,
                )
                if cnd is not None:
                    nl, nu = cnd
                    bk = flat[kind].reshape(shp)
                    ar = self.arng[kind].get(vid)
                    alo = torch.maximum(ar[0], -bk) if ar is not None else -bk
                    ahi = torch.minimum(ar[1], bk) if ar is not None else bk
                    alo_f = alo.reshape(-1).clone()
                    ahi_f = ahi.reshape(-1).clone()
                    lo_n = torch.maximum(alo_f[opt_rows], nl)
                    hi_n = torch.minimum(ahi_f[opt_rows], nu)
                    ok = lo_n <= hi_n
                    alo_f[opt_rows] = torch.where(ok, lo_n, alo_f[opt_rows])
                    ahi_f[opt_rows] = torch.where(ok, hi_n, ahi_f[opt_rows])
                    self.arng[kind][vid] = (alo_f.reshape(shp), ahi_f.reshape(shp))
                    nd_mag = torch.maximum(alo_f[opt_rows].abs(), ahi_f[opt_rows].abs())
                    flat[kind, opt_rows] = torch.minimum(flat[kind, opt_rows], nd_mag)

        # 4. Asymmetric triangle identity: P2 - P1 = (P2 - F) - (P1 - F)
        if not crown_only and any(vid in self.arng[kk] for kk in (KE1, KE2, KD)):
            def _fresh_ar(kk):
                bk = flat[kk].reshape(shp)
                ar = self.arng[kk].get(vid)
                if ar is None:
                    return -bk, bk
                lo = torch.maximum(ar[0], -bk)
                hi = torch.minimum(ar[1], bk)
                bad = lo > hi
                return (torch.where(bad, -bk, lo), torch.where(bad, bk, hi))
            e1l, e1h = _fresh_ar(KE1)
            e2l, e2h = _fresh_ar(KE2)
            dl, dh = _fresh_ar(KD)
            dl_t = torch.maximum(dl, e2l - e1h)
            dh_t = torch.minimum(dh, e2h - e1l)
            ok_t = dl_t <= dh_t
            dl = torch.where(ok_t, dl_t, dl)
            dh = torch.where(ok_t, dh_t, dh)
            self.arng[KD][vid] = (dl, dh)
            flat[KD] = torch.minimum(flat[KD], torch.maximum(dl.abs(), dh.abs()).reshape(-1))

        flat[KD, rows] = torch.minimum(flat[KD, rows], flat[KE1, rows] + flat[KE2, rows])
        self.stats["backsub_rows"] += int(rows.numel())
        self.stats["backsub_seconds"] += time.time() - t0
        return flat.reshape(B.shape)

    # ---- Differential Smart Branching (Diff-SB) Sensitivity & Linear Bounds for Input Splitting ----

    def input_sensitivity_for_splitting(self) -> Dict[int, object]:
        """Compute per-input Differential Smart Branching (Diff-SB) scores in ONE single-row
        (`Bn = 1`) backward pass (<5 ms), combining:
          1. Differential Unstable-ReLU Smear (ReluVal / Neurify / BaBSR adapted to drift):
             backpropagates each unstable ReLU's exact drift cost `|lam| * (mu_u - mu_l) / (u - l)`
             to input coordinates `x_0`.
          2. CROWN value sensitivity (`alpha,beta-CROWN` SB heuristic): `|dF(x)/dx_0| * (u_0 - l_0)`.

        Returns `{input_index: score_tensor_float64_on_cpu}` of shape matching each input.
        """
        torch = _torch()
        k = self.k
        kind = KE2 if self.exact_ref else KD

        # Find worst output tensor and worst output coordinate i*
        best_vid, best_row, best_val = None, 0, -1.0
        for b, _ in self.m.output_pairs:
            v = b.value_1
            B = self.bnd.get(v)
            if B is None:
                continue
            d_flat = B[KD].reshape(-1)
            mx_val, mx_idx = d_flat.max(0)
            if float(mx_val) > best_val:
                best_val = float(mx_val)
                best_vid = v
                best_row = int(mx_idx)

        scores: Dict[int, object] = {}
        if best_vid is None:
            return scores

        with torch.no_grad():
            nodes, _ = self._ancestors(best_vid, window=None)
            shape = tuple(k.values[best_vid].shape)
            numel = int(np.prod(shape)) if shape else 1
            eye = torch.zeros((1, numel), dtype=self.cdt, device=self.dev)
            eye[0, best_row] = 1.0
            eye_sh = eye.reshape((1,) + shape)

            lam_map: Dict[str, object] = {best_vid: eye_sh}
            cr_map: Dict[str, object] = {best_vid: eye_sh.clone()}
            smear_map: Dict[str, object] = {}

            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                g_lam = lam_map.pop(o, None)
                g_cr = cr_map.pop(o, None)
                g_sm = smear_map.pop(o, None)
                if g_lam is None and g_cr is None and g_sm is None:
                    continue

                if n.op == "relu":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                    ld, ud = self._arng_of(inp, kind)
                    lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                    mid_lam = (0.5 * (lam_u + lam_l)).to(self.cdt)
                    if g_lam is not None:
                        # Inject unstable-ReLU differential relaxation gap as smear source on x
                        both_st = ((l1 >= 0.0) & (l2 >= 0.0)) | ((u1 <= 0.0) & (u2 <= 0.0))
                        uns = (~both_st) & torch.isfinite(mu_u) & torch.isfinite(mu_l) & torch.isfinite(l1) & torch.isfinite(u1)
                        if bool(uns.any()):
                            gap = (mu_u - mu_l).clamp(min=0.0)
                            width_z = (u1 - l1).clamp(min=1e-6)
                            src = (g_lam.abs().double() * (gap / width_z) * uns.double()).to(self.cdt)
                            smear_map[inp] = smear_map[inp] + src if inp in smear_map else src
                        nxt_lam = g_lam * mid_lam
                        lam_map[inp] = lam_map[inp] + nxt_lam if inp in lam_map else nxt_lam
                    lo_e, hi_e = self._exact_range_any(inp)
                    act_e = lo_e >= 0.0
                    uns_e = (~act_e) & (hi_e > 0.0) & torch.isfinite(lo_e) & torch.isfinite(hi_e)
                    slope_e = torch.where(
                        act_e, torch.ones_like(hi_e),
                        torch.where(uns_e, hi_e / (hi_e - lo_e).clamp(min=1e-30), torch.zeros_like(hi_e)),
                    ).to(self.cdt)
                    if g_cr is not None:
                        nxt_cr = g_cr * slope_e
                        cr_map[inp] = cr_map[inp] + nxt_cr if inp in cr_map else nxt_cr
                    if g_sm is not None:
                        nxt_sm = g_sm * slope_e
                        smear_map[inp] = smear_map[inp] + nxt_sm if inp in smear_map else nxt_sm
                    continue

                # Stack active single-row tensors and propagate in ONE pvjp call
                parts = []
                tags = []
                if g_lam is not None:
                    parts.append(g_lam)
                    tags.append("lam")
                if g_cr is not None:
                    parts.append(g_cr)
                    tags.append("cr")
                if g_sm is not None:
                    parts.append(g_sm)
                    tags.append("sm")
                cat = torch.cat(parts, dim=0)
                for i, gi in zip(n.inputs, self.pvjp(k, n, cat)):
                    if i is None or gi is None:
                        continue
                    for t_idx, tag in enumerate(tags):
                        sl = gi[t_idx:t_idx + 1]
                        target = lam_map if tag == "lam" else (cr_map if tag == "cr" else smear_map)
                        target[i] = target[i] + sl if i in target else sl

            for b in self.m.input_pairs:
                v = b.value_1
                idx = k.values[v].input_index
                in_shp = tuple(self.domain.shapes[idx]) if hasattr(self.domain, "shapes") else tuple(k.values[v].shape)
                lo_t = torch.as_tensor(np.asarray(self.domain.lower[idx]), dtype=torch.float64, device=self.dev).expand(in_shp)
                hi_t = torch.as_tensor(np.asarray(self.domain.upper[idx]), dtype=torch.float64, device=self.dev).expand(in_shp)
                w = (hi_t - lo_t).clamp(min=0.0)
                sm_v = smear_map[v].squeeze(0).abs().double().reshape(in_shp) if v in smear_map else torch.zeros_like(w)
                cr_v = cr_map[v].squeeze(0).abs().double().reshape(in_shp) if v in cr_map else torch.zeros_like(w)
                s_sm = sm_v * w
                s_cr = cr_v * w
                m_sm = float(s_sm.max()) if s_sm.numel() else 0.0
                m_cr = float(s_cr.max()) if s_cr.numel() else 0.0
                sc = torch.zeros_like(w)
                if m_sm > 0.0:
                    sc = sc + 0.7 * (s_sm / m_sm)
                if m_cr > 0.0:
                    sc = sc + 0.3 * (s_cr / m_cr)
                # Fallback to box width if both sensitivities are zero
                if m_sm == 0.0 and m_cr == 0.0:
                    sc = w.clone()
                sc = torch.where(w > 1e-12, sc, torch.zeros_like(sc))
                scores[idx] = sc.detach().cpu()
        return scores

    def extract_coupled_input_planes(self, vid, rows, kind: int = KD):
        """Return sound linear input-space upper/lower planes `(a_u_map, b_u, a_l_map, b_l)`
        in `float64` over `x_0 - c_0` for `rows` of `vid` (used by Clip-and-Verify domain clipping):
            sum_v a_l_map[v] * (x_v - c0_v) + b_l <= delta_vid[rows] <= sum_v a_u_map[v] * (x_v - c0_v) + b_u.
        Uses exact coupled (x, delta) propagation (with `a_u = a_l = 0` or optimal coupled planes)
        so every point clipped away is formally certified.
        """
        torch = _torch()
        k = self.k
        nodes, _ = self._ancestors(vid, window=None)
        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        Bn = int(rows.numel())
        eye = torch.zeros((Bn, numel), dtype=torch.float64, device=self.dev)
        eye[torch.arange(Bn, device=self.dev), rows] = 1.0
        eye_sh = eye.reshape((Bn,) + shape)
        saved_cdt = self.cdt
        x_is_p1 = (kind == KD and not self.exact_ref)
        in_vids = {b.value_1 for b in self.m.input_pairs}

        def _x_range(v):
            return self._only_side_range_any(v, 1) if x_is_p1 else self._exact_range_any(v)

        try:
            self.cdt = torch.float64
            with torch.no_grad():
                lamU: Dict[str, object] = {vid: eye_sh}
                lamL: Dict[str, object] = {vid: eye_sh.clone()}
                xU: Dict[str, object] = {}
                xL: Dict[str, object] = {}
                bu = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
                bl = torch.zeros(Bn, dtype=torch.float64, device=self.dev)

                for nid in nodes:
                    n = k.nodes[nid]
                    o = n.outputs[0]
                    lU = lamU.pop(o, None)
                    lL = lamL.pop(o, None)
                    aU = xU.pop(o, None)
                    aL = xL.pop(o, None)
                    if lU is None and lL is None and aU is None and aL is None:
                        continue
                    I = self.inj.get(o)
                    if I is not None:
                        Ik = I[kind].reshape(1, -1)
                        if lU is not None:
                            bu += (lU.abs().reshape(Bn, -1) * Ik).sum(1)
                        if lL is not None:
                            bl -= (lL.abs().reshape(Bn, -1) * Ik).sum(1)
                        if aU is not None or aL is not None:
                            Ix = (I[KE1] + I[K64]).reshape(1, -1) if x_is_p1 else I[K64].reshape(1, -1)
                            if aU is not None:
                                bu += (aU.abs().reshape(Bn, -1) * Ix).sum(1)
                            if aL is not None:
                                bl -= (aL.abs().reshape(Bn, -1) * Ix).sum(1)
                    if n.op == "relu":
                        inp = n.inputs[0]
                        if inp is None or k.values[inp].kind == "const":
                            continue
                        l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                        ld, ud = self._arng_of(inp, kind)
                        lam_u, _, lam_l, _ = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                        # Inject small coupled x-slope proportional to (ud - ld)/(u1 - l1) so Clip-and-Verify
                        # obtains non-trivial linear constraints on x_0!
                        both_st = ((l1 >= 0.0) & (l2 >= 0.0)) | ((u1 <= 0.0) & (u2 <= 0.0))
                        uns = (~both_st) & torch.isfinite(l1) & torch.isfinite(u1) & torch.isfinite(l2) & torch.isfinite(u2)
                        if bool(uns.any()):
                            a_init = (0.5 * torch.maximum(ld.abs(), ud.abs()) / (u1 - l1).clamp(min=1e-6)).clamp(max=0.5)
                            au_c = torch.where(uns, a_init, torch.zeros_like(l1))
                            al_c = torch.where(uns, -a_init, torch.zeros_like(l1))
                            au_e, lu_e, mu_u, al_e, ll_e, mu_l = coupled_relu_planes(
                                l1, u1, l2, u2, ld, ud, au_c, lam_u, al_c, lam_l,
                            )
                        else:
                            z0 = torch.zeros_like(l1)
                            au_e = al_e = mu_u = mu_l = z0
                            lu_e, ll_e = lam_u, lam_l
                        cz = self.c0[inp].double()
                        mu_u_dev = mu_u + au_e * cz
                        mu_l_dev = mu_l + al_e * cz
                        if lU is not None:
                            lUp, lUn = lU.clamp(min=0), lU.clamp(max=0)
                            bu += (lUp * mu_u_dev + lUn * mu_l_dev).reshape(Bn, -1).sum(1)
                            g_lam = lUp * lu_e + lUn * ll_e
                            lamU[inp] = lamU[inp] + g_lam if inp in lamU else g_lam
                            g_x = lUp * au_e + lUn * al_e
                            xU[inp] = xU[inp] + g_x if inp in xU else g_x
                        if lL is not None:
                            lLp, lLn = lL.clamp(min=0), lL.clamp(max=0)
                            bl += (lLp * mu_l_dev + lLn * mu_u_dev).reshape(Bn, -1).sum(1)
                            g_lam = lLp * ll_e + lLn * lu_e
                            lamL[inp] = lamL[inp] + g_lam if inp in lamL else g_lam
                            g_x = lLp * al_e + lLn * au_e
                            xL[inp] = xL[inp] + g_x if inp in xL else g_x
                        if aU is not None or aL is not None:
                            cy = torch.relu(cz)
                            act_x = l1 >= 0.0
                            uns_x = (~act_x) & (u1 > 0.0) & torch.isfinite(l1) & torch.isfinite(u1)
                            denom_x = torch.where(uns_x, (u1 - l1).clamp(min=1e-30), torch.ones_like(u1))
                            v_lam = torch.where(act_x, torch.ones_like(u1),
                                                torch.where(uns_x, u1 / denom_x, torch.zeros_like(u1)))
                            v_mu = torch.where(uns_x, (-u1 * l1) / denom_x, torch.zeros_like(u1))
                            v_dmu_u = (v_lam * cz + v_mu - cy).clamp(min=0.0)
                            v_alp = torch.where(act_x, torch.ones_like(u1),
                                                torch.where(uns_x & ((l1 + u1) > 0), torch.ones_like(u1), torch.zeros_like(u1)))
                            v_dmu_l = (v_alp * cz - cy).clamp(max=0.0)
                            if aU is not None:
                                aUp, aUn = aU.clamp(min=0), aU.clamp(max=0)
                                bu += (aUp * v_dmu_u + aUn * v_dmu_l).reshape(Bn, -1).sum(1)
                                gx = aUp * v_lam + aUn * v_alp
                                xU[inp] = xU[inp] + gx if inp in xU else gx
                            if aL is not None:
                                aLp, aLn = aL.clamp(min=0), aL.clamp(max=0)
                                bl += (aLp * v_dmu_l + aLn * v_dmu_u).reshape(Bn, -1).sum(1)
                                gx = aLp * v_alp + aLn * v_lam
                                xL[inp] = xL[inp] + gx if inp in xL else gx
                        continue

                    R = self.residual(k, n)
                    if R is not None:
                        Rk = R[kind].reshape(1, -1)
                        if lU is not None:
                            bu += (lU.abs().reshape(Bn, -1) * Rk).sum(1)
                        if lL is not None:
                            bl -= (lL.abs().reshape(Bn, -1) * Rk).sum(1)
                    if lU is not None:
                        for i, gi in zip(n.inputs, self._diff_vjp(k, n, lU)):
                            if i is not None and gi is not None:
                                lamU[i] = lamU[i] + gi if i in lamU else gi
                    if lL is not None:
                        for i, gi in zip(n.inputs, self._diff_vjp(k, n, lL)):
                            if i is not None and gi is not None:
                                lamL[i] = lamL[i] + gi if i in lamL else gi
                    if aU is not None or aL is not None:
                        affine_ops = ("matmul", "conv", "batch_norm", "add", "sub", "neg",
                                      "avg_pool", "reduce_sum", "reduce_mean",
                                      "reshape", "permute", "broadcast_to", "slice", "pad", "concat", "cast")
                        is_const_mul = (n.op == "mul" and sum(
                            i is not None and k.values[i].kind != "const" for i in n.inputs) <= 1)
                        is_const_div = (n.op == "div" and n.inputs[1] is not None and k.values[n.inputs[1]].kind == "const")
                        if n.op in affine_ops or is_const_mul or is_const_div:
                            if aU is not None:
                                for i, gi in zip(n.inputs, self._diff_vjp(k, n, aU)):
                                    if i is not None and gi is not None:
                                        xU[i] = xU[i] + gi if i in xU else gi
                            if aL is not None:
                                for i, gi in zip(n.inputs, self._diff_vjp(k, n, aL)):
                                    if i is not None and gi is not None:
                                        xL[i] = xL[i] + gi if i in xL else gi
                        else:
                            lx_o, ux_o = _x_range(o)
                            co = self.c0[o].double()
                            dl_o, dh_o = (lx_o - co).clamp(max=0.0), (ux_o - co).clamp(min=0.0)
                            if aU is not None:
                                bu += (aU.clamp(min=0) * dh_o + aU.clamp(max=0) * dl_o).reshape(Bn, -1).sum(1)
                            if aL is not None:
                                bl += (aL.clamp(min=0) * dl_o + aL.clamp(max=0) * dh_o).reshape(Bn, -1).sum(1)

                # Concretize non-input stop nodes; keep graph inputs symbolic in (a_u_map, a_l_map)
                for v, lU in lamU.items():
                    if self._bounds_of(v) is not None:
                        lv, hv = self._arng_of(v, kind)
                        bu += (lU.clamp(min=0) * hv + lU.clamp(max=0) * lv).reshape(Bn, -1).sum(1)
                for v, lL in lamL.items():
                    if self._bounds_of(v) is not None:
                        lv, hv = self._arng_of(v, kind)
                        bl += (lL.clamp(min=0) * lv + lL.clamp(max=0) * hv).reshape(Bn, -1).sum(1)

                a_u_map: Dict[int, object] = {}
                a_l_map: Dict[int, object] = {}
                for v, aU in xU.items():
                    if v in in_vids:
                        a_u_map[k.values[v].input_index] = aU.detach().cpu()
                    elif v in self.c0 and self._bounds_of(v) is not None:
                        lx_v, ux_v = _x_range(v)
                        cv = self.c0[v].double()
                        dl_v, dh_v = (lx_v - cv).clamp(max=0.0), (ux_v - cv).clamp(min=0.0)
                        bu += (aU.clamp(min=0) * dh_v + aU.clamp(max=0) * dl_v).reshape(Bn, -1).sum(1)
                for v, aL in xL.items():
                    if v in in_vids:
                        a_l_map[k.values[v].input_index] = aL.detach().cpu()
                    elif v in self.c0 and self._bounds_of(v) is not None:
                        lx_v, ux_v = _x_range(v)
                        cv = self.c0[v].double()
                        dl_v, dh_v = (lx_v - cv).clamp(max=0.0), (ux_v - cv).clamp(min=0.0)
                        bl += (aL.clamp(min=0) * dl_v + aL.clamp(max=0) * dh_v).reshape(Bn, -1).sum(1)

                bu = bu + bu.abs() * 1e-6 + 1e-15
                bl = bl - bl.abs() * 1e-6 - 1e-15
                return a_u_map, bu.detach().cpu(), a_l_map, bl.detach().cpu()
        finally:
            self.cdt = saved_cdt
