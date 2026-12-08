"""Runtime Numerical Error Certification via Compiler Kernel Instrumentation.

Instead of computing overly conservative error bounds over an entire input domain
(e.g., `box [0, 1]`), this module reformulates certification as a two-phase
compile-time + runtime system:

1. **Compile-Time Analysis & Kernel Instrumentation (`InstrumentationPlan`,
   `instrument_tvm_program`)**:
   - Reuses `match_graphs` and per-kernel hash matching (`_same_tvm_cuda`) to partition
     the matched graph into a statically bitwise-identical prefix (`D == 0` identically)
     and a divergent subgraph.
   - Leaves identical prefix kernels 100% untouched (zero overhead, preserving all
     compiler optimizations and fusion).
   - Rewrites TVM Relax `main` to expose minimal divergent-region entry boundary tensors
     (zero extra kernel FLOPs) and instruments divergent reduction TIR `PrimFunc`s
     in-place with lightweight in-register auxiliary error accumulators
     `(aux_node_out, aux_leaf_out)` while keeping primary arithmetic 100% bit-identical.

2. **Runtime Per-Sample Certification (`RuntimeCertifier.certify_sample`)**:
   - Executes ONLY the instrumented optimized program once on the concrete input `x`.
   - Converts in-kernel float32 auxiliary outputs `(aux_node, aux_leaf)` into outward-
     sound IEEE-754 local rounding bounds (`compute_aux_rho_bound`).
   - Reuses `BacksubAnalyzer` (`OrderOracle`, `_signed_core`, `SumTree`, `fwd`, `backsub`,
     `neurodiff_backsub`) anchored at the concrete observed boundary activations (`V = 0`)
     to produce a tight, 100% formally sound input-specific bound `D(x)` with minimal
     runtime overhead.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import fpmodel as fpm
from .backsub import BacksubAnalyzer, KD, KE1, KE2, K64, KV, _torch
from .certifier import CertifierConfig, TensorProgramCertifier
from .matching import MatchResult


# --------------------------------------------------------------------------------------------
# 1. Sound IEEE-754 Auxiliary-Output -> Local Rounding Error Bound
# --------------------------------------------------------------------------------------------

def compute_aux_rho_bound(aux_node, aux_leaf, y_out, meta: dict):
    """Convert in-kernel float32 auxiliary accumulators `(aux_node, aux_leaf)` into an
    outward-sound float64 per-element rounding error bound for the instrumented kernel.

    Theorem (IEEE-754 outward rounding of non-negative float32 accumulators):
      Every float32 rounding `rn(z) = z_hat` satisfies `|z_hat - z| <= u |z_hat| + eta`
      for all normal and subnormal values. Because every term accumulated into `aux_node`
      and `aux_leaf` is non-negative (`|.| >= 0`), the float32 sums satisfy:
          sum |s_hat| + d * sum_t |r_t| <= aux_node / (1 - gamma_{K + T + 2}) + (K + T) * eta,
          sum |p_hat|                   <= aux_leaf / (1 - gamma_{K + T + 2}) + K * eta.
      Charging both node and leaf sums covers BOTH FMA and separate mul+add (`fp="either"`).

    Returns a float64 tensor of the same shape as `y_out`, or `None` (fail-closed) if any
    auxiliary value is non-finite or `(K + T + 4) * u >= 0.5`.
    """
    torch = _torch()
    if aux_node is None or aux_leaf is None or y_out is None:
        return None
    if not (bool(torch.isfinite(aux_node).all())
            and bool(torch.isfinite(aux_leaf).all())
            and bool(torch.isfinite(y_out).all())):
        return None

    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    K = max(int(meta.get("K", 1)), 1)
    T = max(int(meta.get("T", 1)), 1)
    has_products = bool(meta.get("has_products", True))
    epilogue = str(meta.get("epilogue", "none"))
    div_const = float(meta.get("div_const", 1.0))

    if (K + T + 4) * u >= 0.5:
        return None

    g_sum = fmt.gamma(K + T + 2)
    g_tree = fmt.gamma(T) if T > 1 else 0.0
    inv_denom = 1.0 / (1.0 - g_sum)

    s_node_bar = aux_node.double().clamp(min=0.0) * inv_denom + (K + T) * eta
    s_leaf_bar = aux_leaf.double().clamp(min=0.0) * inv_denom + K * eta

    rho = u * (1.0 + g_tree) * s_node_bar + (K + T + max(T - 1, 0) * T) * eta
    if has_products:
        rho = rho + u * s_leaf_bar + K * eta

    y_abs = y_out.double().abs()
    if epilogue == "div" and div_const > 0.0:
        # Covers IEEE-754 div (0.5 ulp) and up to 1 ulp reciprocal-div soundly
        rho = rho / div_const + 2.01 * u * y_abs + 2.0 * eta
    elif epilogue == "add":
        rho = rho + u * y_abs + eta

    return (rho * fpm.SAFETY).reshape(y_out.shape)


# --------------------------------------------------------------------------------------------
# 2. TVM Scheduled-TIR + Relax Compiler Instrumentation Pass
# --------------------------------------------------------------------------------------------

def _tir_fabs(tvm, T, expr):
    if hasattr(T, "fabs"):
        return T.fabs(expr)
    return T.Call(expr.dtype, tvm.ir.Op.get("tirx.fabs"), [expr])


def _tir_fabs_no_cse(tvm, T, expr):
    """Compute |expr| without sharing `a * b` subexpressions so nvcc preserves FMA contraction
    on primary `acc = acc + a * b` (guarantees 100% bit-identical primary outputs)."""
    if isinstance(expr, T.Mul):
        return _tir_fabs(tvm, T, expr.a) * _tir_fabs(tvm, T, expr.b)
    return _tir_fabs(tvm, T, expr)


def _extract_add_acc_store(T, stmt):
    """If `stmt` is `BufferStore(buf, buf[idx] + rhs, idx)` (or `rhs + buf[idx]`),
    return `(buf, indices, rhs)`; else `None`."""
    if not isinstance(stmt, T.BufferStore):
        return None
    val = stmt.value
    if not isinstance(val, T.Add):
        return None

    def _same_load(e):
        if not isinstance(e, T.BufferLoad):
            return False
        if not e.buffer.same_as(stmt.buffer):
            return False
        if len(e.indices) != len(stmt.indices):
            return False
        return all(str(a) == str(b) for a, b in zip(e.indices, stmt.indices))

    if _same_load(val.a):
        return stmt.buffer, list(stmt.indices), val.b
    if _same_load(val.b):
        return stmt.buffer, list(stmt.indices), val.a
    return None


def _expr_has_mul(T, expr) -> bool:
    stack = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, T.Mul):
            return True
        for attr in ("a", "b", "value", "condition", "true_value", "false_value"):
            v = getattr(e, attr, None)
            if v is not None and not isinstance(v, (int, float, str, bool)):
                stack.append(v)
        args = getattr(e, "args", None)
        if args is not None:
            stack.extend(list(args))
    return False


def _find_buffer_load(T, expr, target_buf):
    """Return the first `BufferLoad` reading `target_buf` inside `expr`, else `None`."""
    stack = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, T.BufferLoad) and e.buffer.same_as(target_buf):
            return e
        for attr in ("a", "b", "value", "condition", "true_value", "false_value"):
            v = getattr(e, attr, None)
            if v is not None and not isinstance(v, (int, float, str, bool)):
                stack.append(v)
        args = getattr(e, "args", None)
        if args is not None:
            stack.extend(list(args))
    return None


def _clone_buffer(T, src_buf, name: str, scope: Optional[str] = None):
    sc = scope if scope is not None else src_buf.scope()
    return T.decl_buffer(
        list(src_buf.shape),
        "float32",
        name=name,
        scope=sc,
    )


def _fresh_loop_and_block(tvm, T, loop_stmt, *, new_block_name: str, new_buf, new_init_stmt,
                          new_body_stmt, new_reads, new_writes):
    """Clone a loop nest wrapping a single `SBlockRealize` with fresh loop & block iter vars
    so SSA uniqueness is preserved when emitting sibling cross-thread reduction blocks."""
    vmap = {}

    def _sub(node):
        return T.stmt_functor.substitute(node, vmap)

    def _rebuild(st):
        if isinstance(st, T.For):
            new_lv = T.Var(st.loop_var.name + "_aux", st.loop_var.dtype)
            vmap[st.loop_var] = new_lv
            return T.For(
                new_lv,
                _sub(st.min),
                _sub(st.extent),
                st.kind,
                _rebuild(st.body),
                st.thread_binding,
                st.annotations,
            )
        if isinstance(st, T.SBlockRealize):
            blk = st.block
            new_ivs = []
            for iv in blk.iter_vars:
                nv = T.Var(iv.var.name + "_aux", iv.var.dtype)
                vmap[iv.var] = nv
                new_ivs.append(T.IterVar(iv.dom, nv, iv.iter_type, iv.thread_tag))
            new_blk = T.SBlock(
                iter_vars=new_ivs,
                reads=[T.BufferRegion(r.buffer, [tvm.ir.Range.from_min_extent(_sub(rg.min), _sub(rg.extent)) for rg in r.region]) for r in new_reads],
                writes=[T.BufferRegion(w.buffer, [tvm.ir.Range.from_min_extent(_sub(rg.min), _sub(rg.extent)) for rg in w.region]) for w in new_writes],
                name_hint=new_block_name,
                body=_sub(new_body_stmt),
                init=_sub(new_init_stmt) if new_init_stmt is not None else None,
            )
            return T.SBlockRealize(
                [_sub(iv_val) for iv_val in st.iter_values],
                _sub(st.predicate),
                new_blk,
            )
        return _sub(st)

    return _rebuild(loop_stmt)


def _instrument_tir_primfunc(tvm, prim_fn):
    """Instrument a scheduled TVM `PrimFunc` reduction kernel with lightweight in-register
    auxiliary error accumulators `(aux_node_out, aux_leaf_out)` while keeping primary
    computation 100% bit-identical.

    Supports:
      - Pattern 1 (`dlight.gpu.Reduction`): `rf_init` -> `rf_update` -> cross-thread `SBlock`
        -> epilogue (e.g., `fused_matmul_add`, `mean`, `reduce_sum`).
      - Pattern 2 (Serial `dlight.gpu.Fallback`): single serial reduction `SBlock` (with or
        without epilogue) and no cross-thread reduce axis.

    Returns `(new_prim_fn, aux_meta)` on success, or `(None, None)` (fail-closed) if the
    `PrimFunc` does not match a verified reduction pattern.
    """
    T = tvm.tirx if hasattr(tvm, "tirx") else tvm.tir
    if not isinstance(prim_fn.body, T.SBlockRealize):
        return None, None
    root_realize = prim_fn.body
    root_blk = root_realize.block
    if not prim_fn.params:
        return None, None
    out_param = prim_fn.params[-1]
    out_buf = prim_fn.buffer_map.get(out_param)
    if out_buf is None or str(out_buf.dtype) != "float32":
        return None, None

    # Collect all SBlockRealizes inside root_blk.body
    sblock_realizes = []

    def _collect(st):
        if isinstance(st, T.SBlockRealize):
            sblock_realizes.append(st)
            _collect(st.block.body)
        elif isinstance(st, T.For):
            _collect(st.body)
        elif isinstance(st, T.SeqStmt):
            for s in st.seq:
                _collect(s)
        elif isinstance(st, T.IfThenElse):
            _collect(st.then_case)
            if st.else_case is not None:
                _collect(st.else_case)

    _collect(root_blk.body)

    alloc_set = {b for b in root_blk.alloc_buffers}

    # ---- Pattern 1: dlight.gpu.Reduction (rf_init -> rf_update -> cross-thread red -> epilogue) ----
    rf_update_sr = None
    rf_buf = None
    rf_idx = None
    rf_rhs = None
    for sr in sblock_realizes:
        blk = sr.block
        if blk.init is not None:
            continue
        parsed = _extract_add_acc_store(T, blk.body)
        if parsed is None:
            continue
        buf, idx, rhs = parsed
        if buf in alloc_set and buf.scope() == "local":
            rf_update_sr = sr
            rf_buf, rf_idx, rf_rhs = buf, idx, rhs
            break

    if rf_update_sr is not None:
        # Locate rf_init, cross-thread red block, and epilogue block
        rf_init_sr = None
        red_sr = None
        red_out_buf = None
        red_out_idx = None
        red_rf_load = None
        for sr in sblock_realizes:
            blk = sr.block
            if sr.same_as(rf_update_sr):
                continue
            if (isinstance(blk.body, T.BufferStore)
                    and blk.body.buffer.same_as(rf_buf)
                    and isinstance(blk.body.value, T.FloatImm)
                    and float(blk.body.value.value) == 0.0):
                rf_init_sr = sr
            elif blk.init is not None:
                parsed = _extract_add_acc_store(T, blk.body)
                if parsed is not None:
                    rbuf, ridx, rrhs = parsed
                    if isinstance(rrhs, T.BufferLoad) and rrhs.buffer.same_as(rf_buf):
                        red_sr = sr
                        red_out_buf, red_out_idx, red_rf_load = rbuf, ridx, rrhs

        if rf_init_sr is not None and red_sr is not None:
            # Find epilogue block (writes out_buf reading red_out_buf) if red_out_buf != out_buf
            epi_sr = None
            epi_kind = "none"
            div_const = 1.0
            epi_loc_load = None
            if not red_out_buf.same_as(out_buf):
                for sr in sblock_realizes:
                    blk = sr.block
                    if (isinstance(blk.body, T.BufferStore)
                            and blk.body.buffer.same_as(out_buf)):
                        ld = _find_buffer_load(T, blk.body.value, red_out_buf)
                        if ld is not None:
                            epi_sr = sr
                            epi_loc_load = ld
                            val = blk.body.value
                            if isinstance(val, T.Div) and isinstance(val.b, T.FloatImm):
                                epi_kind = "div"
                                div_const = float(val.b.value)
                            elif isinstance(val, T.Add):
                                epi_kind = "add"
                            elif isinstance(val, T.BufferLoad):
                                epi_kind = "none"
                            else:
                                epi_sr = None  # Unknown epilogue -> fail closed
                            break
                if epi_sr is None:
                    return None, None

            # Compute exact K, T, L, tree depth d_tree
            L_ser = 1
            for iv in rf_update_sr.block.iter_vars:
                if iv.iter_type == T.IterVar.CommReduce:
                    if not isinstance(iv.dom.extent, T.IntImm):
                        return None, None
                    L_ser *= int(iv.dom.extent.value)
            T_thr = 1
            for iv in red_sr.block.iter_vars:
                if iv.iter_type == T.IterVar.CommReduce:
                    if not isinstance(iv.dom.extent, T.IntImm):
                        return None, None
                    T_thr *= int(iv.dom.extent.value)
            K_tot = L_ser * T_thr
            if K_tot <= 0 or T_thr <= 0:
                return None, None
            d_tree = int(math.ceil(math.log2(max(T_thr, 1))))
            has_prods = _expr_has_mul(T, rf_rhs)

            # Allocate auxiliary buffers
            aux_node_rf = _clone_buffer(T, rf_buf, "aux_node_rf_local", scope="local")
            aux_leaf_rf = _clone_buffer(T, rf_buf, "aux_leaf_rf_local", scope="local")
            aux_node_out_p = T.Var("aux_node_out", "handle")
            aux_leaf_out_p = T.Var("aux_leaf_out", "handle")
            aux_node_out = _clone_buffer(T, out_buf, "aux_node_out", scope="global")
            aux_leaf_out = _clone_buffer(T, out_buf, "aux_leaf_out", scope="global")
            if red_out_buf.same_as(out_buf):
                aux_node_loc = aux_node_out
                aux_leaf_loc = aux_leaf_out
                new_allocs = list(root_blk.alloc_buffers) + [aux_node_rf, aux_leaf_rf]
            else:
                aux_node_loc = _clone_buffer(T, red_out_buf, "aux_node_local", scope=red_out_buf.scope())
                aux_leaf_loc = _clone_buffer(T, red_out_buf, "aux_leaf_local", scope=red_out_buf.scope())
                new_allocs = list(root_blk.alloc_buffers) + [aux_node_rf, aux_leaf_rf, aux_node_loc, aux_leaf_loc]

            def _point_region(buf, idxs):
                regs = []
                for idx_e in idxs:
                    one = T.IntImm(idx_e.dtype, 1) if hasattr(idx_e, "dtype") else 1
                    regs.append(tvm.ir.Range.from_min_extent(idx_e, one))
                return T.BufferRegion(buf, regs)

            # Locate the immediate loop nest enclosing red_sr inside root_blk.body
            def _contains_sr(st, target):
                if st.same_as(target):
                    return True
                if isinstance(st, T.For):
                    return _contains_sr(st.body, target)
                if isinstance(st, T.SeqStmt):
                    return any(_contains_sr(s, target) for s in st.seq)
                if isinstance(st, T.SBlockRealize):
                    return _contains_sr(st.block.body, target)
                if isinstance(st, T.IfThenElse):
                    return _contains_sr(st.then_case, target) or (
                        st.else_case is not None and _contains_sr(st.else_case, target)
                    )
                return False

            def _rewrite_stmt(st):
                if isinstance(st, T.SeqStmt):
                    new_seq = []
                    for s in st.seq:
                        if _contains_sr(s, red_sr) and not _contains_sr(s, rf_update_sr):
                            # Keep primary cross-thread reduction loop UNTOUCHED, then emit
                            # 2 sibling register-only cross-thread reductions for aux_node & aux_leaf!
                            new_seq.append(s)
                            rf_ld_idxs = list(red_rf_load.indices)
                            node_rhs = T.BufferLoad(aux_node_rf, rf_ld_idxs)
                            if d_tree > 0:
                                node_rhs = node_rhs + T.FloatImm("float32", float(d_tree)) * _tir_fabs(tvm, T, T.BufferLoad(rf_buf, rf_ld_idxs))
                            node_init = T.BufferStore(aux_node_loc, T.FloatImm("float32", 0.0), red_out_idx)
                            node_body = T.BufferStore(
                                aux_node_loc,
                                T.BufferLoad(aux_node_loc, red_out_idx) + node_rhs,
                                red_out_idx,
                            )
                            node_reads = [_point_region(aux_node_rf, rf_ld_idxs)]
                            if d_tree > 0:
                                node_reads.append(_point_region(rf_buf, rf_ld_idxs))
                            node_writes = [_point_region(aux_node_loc, red_out_idx)]
                            s_node = _fresh_loop_and_block(
                                tvm, T, s, new_block_name="aux_node_red", new_buf=aux_node_loc,
                                new_init_stmt=node_init, new_body_stmt=node_body,
                                new_reads=node_reads, new_writes=node_writes,
                            )
                            leaf_init = T.BufferStore(aux_leaf_loc, T.FloatImm("float32", 0.0), red_out_idx)
                            leaf_body = T.BufferStore(
                                aux_leaf_loc,
                                T.BufferLoad(aux_leaf_loc, red_out_idx) + T.BufferLoad(aux_leaf_rf, rf_ld_idxs),
                                red_out_idx,
                            )
                            s_leaf = _fresh_loop_and_block(
                                tvm, T, s, new_block_name="aux_leaf_red", new_buf=aux_leaf_loc,
                                new_init_stmt=leaf_init, new_body_stmt=leaf_body,
                                new_reads=[_point_region(aux_leaf_rf, rf_ld_idxs)],
                                new_writes=[_point_region(aux_leaf_loc, red_out_idx)],
                            )
                            new_seq.append(s_node)
                            new_seq.append(s_leaf)
                        else:
                            new_seq.append(_rewrite_stmt(s))
                    return T.SeqStmt(new_seq)
                if isinstance(st, T.For):
                    return T.For(
                        st.loop_var, st.min, st.extent, st.kind,
                        _rewrite_stmt(st.body), st.thread_binding, st.annotations,
                    )
                if isinstance(st, T.IfThenElse):
                    return T.IfThenElse(
                        st.condition,
                        _rewrite_stmt(st.then_case),
                        _rewrite_stmt(st.else_case) if st.else_case is not None else None,
                    )
                if isinstance(st, T.SBlockRealize):
                    blk = st.block
                    if st.same_as(rf_init_sr):
                        init_idxs = list(blk.body.indices)
                        nbody = T.SeqStmt([
                            blk.body,
                            T.BufferStore(aux_node_rf, T.FloatImm("float32", 0.0), init_idxs),
                            T.BufferStore(aux_leaf_rf, T.FloatImm("float32", 0.0), init_idxs),
                        ])
                        nwrites = list(blk.writes) + [_point_region(aux_node_rf, init_idxs), _point_region(aux_leaf_rf, init_idxs)]
                        nblk = T.SBlock(
                            blk.iter_vars, blk.reads, nwrites, blk.name_hint, nbody,
                            blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                        )
                        return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                    if st.same_as(rf_update_sr):
                        # Primary update FIRST & UNTOUCHED, then in-register fabs accumulation!
                        nbody = T.SeqStmt([
                            blk.body,
                            T.BufferStore(
                                aux_node_rf,
                                T.BufferLoad(aux_node_rf, rf_idx) + _tir_fabs(tvm, T, T.BufferLoad(rf_buf, rf_idx)),
                                rf_idx,
                            ),
                            T.BufferStore(
                                aux_leaf_rf,
                                T.BufferLoad(aux_leaf_rf, rf_idx) + _tir_fabs_no_cse(tvm, T, rf_rhs),
                                rf_idx,
                            ),
                        ])
                        nreads = list(blk.reads) + [_point_region(aux_node_rf, rf_idx), _point_region(aux_leaf_rf, rf_idx)]
                        nwrites = list(blk.writes) + [_point_region(aux_node_rf, rf_idx), _point_region(aux_leaf_rf, rf_idx)]
                        nblk = T.SBlock(
                            blk.iter_vars, nreads, nwrites, blk.name_hint, nbody,
                            blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                        )
                        return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                    if epi_sr is not None and st.same_as(epi_sr):
                        g_idxs = list(blk.body.indices)
                        l_idxs = list(epi_loc_load.indices)
                        nbody = T.SeqStmt([
                            blk.body,
                            T.BufferStore(aux_node_out, T.BufferLoad(aux_node_loc, l_idxs), g_idxs),
                            T.BufferStore(aux_leaf_out, T.BufferLoad(aux_leaf_loc, l_idxs), g_idxs),
                        ])
                        nreads = list(blk.reads) + [_point_region(aux_node_loc, l_idxs), _point_region(aux_leaf_loc, l_idxs)]
                        nwrites = list(blk.writes) + [_point_region(aux_node_out, g_idxs), _point_region(aux_leaf_out, g_idxs)]
                        nblk = T.SBlock(
                            blk.iter_vars, nreads, nwrites, blk.name_hint, nbody,
                            blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                        )
                        return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                    nblk = T.SBlock(
                        blk.iter_vars, blk.reads, blk.writes, blk.name_hint,
                        _rewrite_stmt(blk.body), blk.init, blk.alloc_buffers,
                        blk.match_buffers, blk.annotations,
                    )
                    return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                return st

            new_root_body = _rewrite_stmt(root_blk.body)
            new_root_blk = T.SBlock(
                root_blk.iter_vars, root_blk.reads, root_blk.writes, root_blk.name_hint,
                new_root_body, root_blk.init, new_allocs, root_blk.match_buffers, root_blk.annotations,
            )
            new_body = T.SBlockRealize(root_realize.iter_values, root_realize.predicate, new_root_blk)
            new_params = list(prim_fn.params) + [aux_node_out_p, aux_leaf_out_p]
            new_bmap = dict(prim_fn.buffer_map)
            new_bmap[aux_node_out_p] = aux_node_out
            new_bmap[aux_leaf_out_p] = aux_leaf_out
            new_fn = T.PrimFunc(
                params=new_params,
                body=new_body,
                ret_type=prim_fn.ret_type,
                buffer_map=new_bmap,
                attrs=prim_fn.attrs,
            )
            aux_meta = {
                "pattern": "cross_thread_rf",
                "K": K_tot,
                "T": T_thr,
                "L": L_ser,
                "d_tree": d_tree,
                "has_products": has_prods,
                "epilogue": epi_kind,
                "div_const": div_const,
            }
            return new_fn, aux_meta

    # ---- Pattern 2: Serial reduction SBlock (dlight.gpu.Fallback) ----
    # Matches a single SBlock with `init is None` where `acc_buf[idx] = acc_buf[idx] + rhs`
    # and `acc_buf` is initialized by a sibling 0.0f store (no cross-thread reduction).
    ser_upd_sr = None
    ser_buf = None
    ser_idx = None
    ser_rhs = None
    for sr in sblock_realizes:
        blk = sr.block
        if blk.init is not None:
            continue
        parsed = _extract_add_acc_store(T, blk.body)
        if parsed is None:
            continue
        buf, idx, rhs = parsed
        has_red_iv = any(iv.iter_type == T.IterVar.CommReduce for iv in blk.iter_vars)
        if has_red_iv and (buf.same_as(out_buf) or buf in alloc_set):
            ser_upd_sr = sr
            ser_buf, ser_idx, ser_rhs = buf, idx, rhs
            break

    if ser_upd_sr is not None:
        ser_init_sr = None
        for sr in sblock_realizes:
            if sr.same_as(ser_upd_sr):
                continue
            blk = sr.block
            if (isinstance(blk.body, T.BufferStore)
                    and blk.body.buffer.same_as(ser_buf)
                    and isinstance(blk.body.value, T.FloatImm)
                    and float(blk.body.value.value) == 0.0):
                ser_init_sr = sr
                break
        if ser_init_sr is not None and ser_buf.same_as(out_buf):
            K_ser = 1
            for iv in ser_upd_sr.block.iter_vars:
                if iv.iter_type == T.IterVar.CommReduce:
                    if not isinstance(iv.dom.extent, T.IntImm):
                        return None, None
                    K_ser *= int(iv.dom.extent.value)
            if K_ser <= 0:
                return None, None
            has_prods = _expr_has_mul(T, ser_rhs)
            aux_node_out_p = T.Var("aux_node_out", "handle")
            aux_leaf_out_p = T.Var("aux_leaf_out", "handle")
            aux_node_out = _clone_buffer(T, out_buf, "aux_node_out", scope="global")
            aux_leaf_out = _clone_buffer(T, out_buf, "aux_leaf_out", scope="global")

            def _pt_reg(buf, idxs):
                regs = []
                for idx_e in idxs:
                    one = T.IntImm(idx_e.dtype, 1) if hasattr(idx_e, "dtype") else 1
                    regs.append(tvm.ir.Range.from_min_extent(idx_e, one))
                return T.BufferRegion(buf, regs)

            def _rw_ser(st):
                if isinstance(st, T.SeqStmt):
                    return T.SeqStmt([_rw_ser(s) for s in st.seq])
                if isinstance(st, T.For):
                    return T.For(
                        st.loop_var, st.min, st.extent, st.kind,
                        _rw_ser(st.body), st.thread_binding, st.annotations,
                    )
                if isinstance(st, T.IfThenElse):
                    return T.IfThenElse(
                        st.condition,
                        _rw_ser(st.then_case),
                        _rw_ser(st.else_case) if st.else_case is not None else None,
                    )
                if isinstance(st, T.SBlockRealize):
                    blk = st.block
                    if st.same_as(ser_init_sr):
                        idxs = list(blk.body.indices)
                        nbody = T.SeqStmt([
                            blk.body,
                            T.BufferStore(aux_node_out, T.FloatImm("float32", 0.0), idxs),
                            T.BufferStore(aux_leaf_out, T.FloatImm("float32", 0.0), idxs),
                        ])
                        nwrites = list(blk.writes) + [_pt_reg(aux_node_out, idxs), _pt_reg(aux_leaf_out, idxs)]
                        nblk = T.SBlock(
                            blk.iter_vars, blk.reads, nwrites, blk.name_hint, nbody,
                            blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                        )
                        return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                    if st.same_as(ser_upd_sr):
                        nbody = T.SeqStmt([
                            blk.body,
                            T.BufferStore(
                                aux_node_out,
                                T.BufferLoad(aux_node_out, ser_idx) + _tir_fabs(tvm, T, T.BufferLoad(ser_buf, ser_idx)),
                                ser_idx,
                            ),
                            T.BufferStore(
                                aux_leaf_out,
                                T.BufferLoad(aux_leaf_out, ser_idx) + _tir_fabs_no_cse(tvm, T, ser_rhs),
                                ser_idx,
                            ),
                        ])
                        nreads = list(blk.reads) + [_pt_reg(aux_node_out, ser_idx), _pt_reg(aux_leaf_out, ser_idx)]
                        nwrites = list(blk.writes) + [_pt_reg(aux_node_out, ser_idx), _pt_reg(aux_leaf_out, ser_idx)]
                        nblk = T.SBlock(
                            blk.iter_vars, nreads, nwrites, blk.name_hint, nbody,
                            blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                        )
                        return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                    nblk = T.SBlock(
                        blk.iter_vars, blk.reads, blk.writes, blk.name_hint,
                        _rw_ser(blk.body), blk.init, blk.alloc_buffers,
                        blk.match_buffers, blk.annotations,
                    )
                    return T.SBlockRealize(st.iter_values, st.predicate, nblk)
                return st

            new_root_blk = T.SBlock(
                root_blk.iter_vars, root_blk.reads, root_blk.writes, root_blk.name_hint,
                _rw_ser(root_blk.body), root_blk.init, root_blk.alloc_buffers,
                root_blk.match_buffers, root_blk.annotations,
            )
            new_body = T.SBlockRealize(root_realize.iter_values, root_realize.predicate, new_root_blk)
            new_params = list(prim_fn.params) + [aux_node_out_p, aux_leaf_out_p]
            new_bmap = dict(prim_fn.buffer_map)
            new_bmap[aux_node_out_p] = aux_node_out
            new_bmap[aux_leaf_out_p] = aux_leaf_out
            new_fn = T.PrimFunc(
                params=new_params, body=new_body, ret_type=prim_fn.ret_type,
                buffer_map=new_bmap, attrs=prim_fn.attrs,
            )
            aux_meta = {
                "pattern": "serial",
                "K": K_ser,
                "T": 1,
                "L": K_ser,
                "d_tree": 0,
                "has_products": has_prods,
                "epilogue": "none",
                "div_const": 1.0,
            }
            return new_fn, aux_meta

    return None, None


# --------------------------------------------------------------------------------------------
# 3. TVM Relax Module Rewriter & Instrumented Compiled Program Wrapper
# --------------------------------------------------------------------------------------------

@dataclass
class InstrumentedTVMProgram:
    """Compiled TVM program instrumented with boundary taps and in-kernel auxiliary error
    accumulators. Calling `run_with_aux(*inputs)` executes ONE GPU VM invocation and returns
    `(primary_output, aux_dict)` where `primary_output` is bit-identical to the uninstrumented
    program."""

    vm: Any
    main_fn: Any
    dev: Any
    n_primary: int
    tap_names: List[str]                           # canonical vid per tapped boundary tensor
    kernel_aux_specs: List[Tuple[str, dict]]       # (kname, aux_meta) -> 2 outputs (node, leaf) each
    lowered_instrumented: Any
    cuda_source: str = ""
    compile_seconds: float = 0.0

    def run_with_aux(self, *inputs) -> Tuple[Any, Dict[str, Any]]:
        import compilers
        torch = _torch()
        tvm = compilers._import_tvm()
        out = self.main_fn(*[tvm.runtime.from_dlpack(x.to(self.dev).contiguous()) for x in inputs])
        outs = [out] if hasattr(out, "numpy") else list(out)
        # Clone out of TVM VM's reused storage pool (fast on-GPU copy)
        tensors = [torch.from_dlpack(o).clone() for o in outs]
        prim = tensors[:self.n_primary]
        primary_out = prim[0] if len(prim) == 1 else tuple(prim)

        pos = self.n_primary
        taps: Dict[str, Any] = {}
        for vid in self.tap_names:
            taps[vid] = tensors[pos]
            pos += 1
        kernel_aux: Dict[str, Tuple[Any, Any, dict]] = {}
        for kname, meta in self.kernel_aux_specs:
            kernel_aux[kname] = (tensors[pos], tensors[pos + 1], meta)
            pos += 2
        return primary_out, {"taps": taps, "kernel_aux": kernel_aux}

    def __call__(self, *inputs):
        y, _ = self.run_with_aux(*inputs)
        return y


def _map_relax_calls_to_graph(g, lowered):
    """Map canonical/source TensorGraph value IDs `vid` to Relax `call_tir` indices & `Var`s
    using the exact same constant-digest + DAG anchoring as `_attach_tvm_per_kernel_hashes`."""
    main = lowered["main"]
    var_to_call: Dict[object, int] = {}
    var_const_hashes: Dict[object, set] = {}
    calls: List[dict] = []

    def _const_digest(arr: np.ndarray) -> tuple:
        a = np.ascontiguousarray(arr)
        return (str(a.dtype), tuple(a.shape), hashlib.sha1(a.tobytes()).hexdigest())

    def _sinfo_shape(sinfo):
        if hasattr(sinfo, "shape") and not hasattr(sinfo, "fields"):
            try:
                return tuple(int(d) for d in sinfo.shape)
            except Exception:
                return None
        return None

    for blk in main.body.blocks:
        for b in blk.bindings:
            val = b.value
            if getattr(getattr(val, "op", None), "name", None) != "relax.call_tir":
                continue
            gv = val.args[0]
            kname = str(gv.name_hint)
            idx = len(calls)
            c_hashes = set()
            prod_calls = set()
            arg_vars = []
            all_const = True
            for a in val.args[1]:
                if type(a).__name__ == "Constant":
                    arr = a.data.numpy()
                    if arr.size >= 2:
                        c_hashes.add(_const_digest(arr))
                elif a in var_const_hashes and a not in var_to_call:
                    c_hashes.update(var_const_hashes[a])
                else:
                    all_const = False
                    arg_vars.append(a)
                    if a in var_to_call:
                        prod_calls.add(var_to_call[a])
                        if a in var_const_hashes:
                            c_hashes.update(var_const_hashes[a])
            calls.append({
                "idx": idx,
                "kname": kname,
                "gv": gv,
                "var": b.var,
                "arg_vars": arg_vars,
                "const_hashes": c_hashes,
                "prods": prod_calls,
                "out_shape": _sinfo_shape(val.sinfo_args[0]),
                "pure_const": all_const,
            })
            if all_const:
                var_const_hashes[b.var] = set(c_hashes)
            else:
                var_to_call[b.var] = idx
    return calls


def instrument_tvm_program(
    compiled_tvm,
    tap_call_specs: List[Tuple[str, int]],
    aux_kernel_names: Sequence[str],
    example_inputs: Sequence[Any],
    *,
    verify_bitwise: bool = True,
) -> InstrumentedTVMProgram:
    """Instrument an already-scheduled TVM Relax `CompiledProgram` with:
      1. Zero-overhead Relax boundary taps (`tap_call_specs`: list of `(vid, call_idx)`).
      2. In-kernel TIR auxiliary error accumulators for `aux_kernel_names` (`PrimFunc`s).

    Rebuilds the instrumented IRModule using the exact same CUDA pipeline and verifies
    bit-for-bit equality of the primary output on `example_inputs` (fail-closed).
    """
    import json
    import os
    import compilers
    torch = _torch()
    tvm = compilers._import_tvm()
    from tvm import relax
    import tvm.relax.backend.cuda.pipeline as cuda_pipeline

    t0 = time.time()
    dev = example_inputs[0].device
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()

    # Persistent disk cache for instrumented TVM Relax executables (zero repeated nvcc rebuilds!)
    cache_dir = (getattr(compiled_tvm, "meta", None) or {}).get("cache_dir")
    inst_so_path = None
    inst_meta_path = None
    if cache_dir:
        ikey_raw = json.dumps(
            {"v": 3, "taps": list(tap_call_specs), "aux": sorted(set(aux_kernel_names))},
            sort_keys=True,
        ).encode()
        ikey = hashlib.sha256(ikey_raw).hexdigest()[:16]
        inst_so_path = os.path.join(cache_dir, f"inst_{ikey}.so")
        inst_meta_path = os.path.join(cache_dir, f"inst_{ikey}.json")
        if os.path.isfile(inst_so_path) and os.path.isfile(inst_meta_path):
            try:
                with open(inst_meta_path, "r", encoding="utf-8") as f:
                    md = json.load(f)
                mod_rt = tvm.runtime.load_module(inst_so_path)
                vm = relax.VirtualMachine(mod_rt, tvm.cuda(dev_id))
                inst_prog = InstrumentedTVMProgram(
                    vm=vm,
                    main_fn=vm["main"],
                    dev=dev,
                    n_primary=int(md["n_primary"]),
                    tap_names=list(md["tap_names"]),
                    kernel_aux_specs=[(str(k), dict(m)) for k, m in md["kernel_aux_specs"]],
                    lowered_instrumented=None,
                    cuda_source="",
                    compile_seconds=float(md.get("compile_seconds", 0.0)),
                )
                if verify_bitwise:
                    with torch.no_grad():
                        y_ref = compiled_tvm(*example_inputs)
                        y_inst, _ = inst_prog.run_with_aux(*example_inputs)
                        ref_list = list(y_ref) if isinstance(y_ref, tuple) else [y_ref]
                        inst_list = list(y_inst) if isinstance(y_inst, tuple) else [y_inst]
                        if len(ref_list) != len(inst_list) or any(
                            not torch.equal(a.to(dev), b.to(dev)) for a, b in zip(ref_list, inst_list)
                        ):
                            raise RuntimeError("cached instrumented TVM failed bitwise check")
                return inst_prog
            except Exception:
                pass

    lowered = compiled_tvm.meta.get("tvm_lowered")
    if lowered is None:
        raise RuntimeError("TVM program has no lowered IRModule in meta['tvm_lowered']")
    opt_level = compiled_tvm.options.get("opt_level")
    pass_opt = 0 if opt_level is None else int(opt_level)
    target = tvm.target.Target("cuda")
    compilers._cuda_toolkit_on_path()

    # 1. Instrument requested PrimFuncs in TIR (fail-closed per kernel) and register
    # every PrimFunc into BlockBuilder via `bb.add_func` so every GlobalVar carries its
    # exact inferred FuncStructInfo (including newly added aux output buffers).
    target_kset = set(aux_kernel_names)
    inst_pfs: Dict[str, Tuple[Any, dict, Any]] = {}
    gv_remap: Dict[str, Any] = {}
    bb = relax.BlockBuilder()
    for gv in lowered.get_global_vars():
        fn = lowered[gv]
        kname = str(gv.name_hint)
        if kname == "main":
            continue
        if kname in target_kset and type(fn).__name__ == "PrimFunc":
            new_pf, aux_meta = _instrument_tir_primfunc(tvm, fn)
            if new_pf is not None:
                new_gv = bb.add_func(new_pf, kname)
                inst_pfs[kname] = (new_pf, aux_meta, new_gv)
                gv_remap[kname] = new_gv
                continue
        gv_remap[kname] = bb.add_func(fn, kname)

    # 2. Rebuild Relax `main` via BlockBuilder so every Call/Tuple/TupleGetItem gets
    # normalized struct_info automatically for TVM's downstream dataflow passes.
    main = lowered["main"]
    tap_by_call: Dict[int, List[str]] = {}
    for vid, cidx in tap_call_specs:
        tap_by_call.setdefault(cidx, []).append(vid)

    var_remap: Dict[Any, Any] = {}

    def _remap_expr(e):
        if e in var_remap:
            return var_remap[e]
        if isinstance(e, relax.Tuple):
            return relax.Tuple([_remap_expr(f) for f in e.fields])
        if isinstance(e, relax.Call):
            return relax.Call(
                e.op,
                [_remap_expr(a) for a in e.args],
                e.attrs,
                e.sinfo_args,
            )
        if isinstance(e, relax.TupleGetItem):
            return relax.TupleGetItem(_remap_expr(e.tuple_value), e.index)
        return e

    tapped_vars: List[Tuple[str, Any]] = []
    aux_vars: List[Tuple[str, Any, Any, dict]] = []
    call_idx = 0
    orig_ret_var = main.body.body
    n_primary = 1
    orig_prim_fields: Optional[List[Any]] = None

    main_attrs = dict(main.attrs) if main.attrs is not None else {}
    with bb.function("main", list(main.params), attrs=main_attrs):
        with bb.dataflow():
            for blk in main.body.blocks:
                for b in blk.bindings:
                    val = b.value
                    if getattr(getattr(val, "op", None), "name", None) == "relax.call_tir":
                        gv = val.args[0]
                        kname = str(gv.name_hint)
                        cur_cidx = call_idx
                        call_idx += 1
                        remapped_args = _remap_expr(val.args[1])
                        orig_sinfo = val.sinfo_args[0]
                        if kname in inst_pfs:
                            _, aux_meta, new_gv = inst_pfs[kname]
                            aux_sinfo = relax.TensorStructInfo(orig_sinfo.shape, "float32")
                            tup_sinfo = relax.TupleStructInfo([orig_sinfo, aux_sinfo, aux_sinfo])
                            new_call = relax.Call(val.op, [new_gv, remapped_args], val.attrs, [tup_sinfo])
                            tup_var = bb.emit(new_call, name_hint=f"{b.var.name_hint}_inst")
                            prim_var = bb.emit(relax.TupleGetItem(tup_var, 0), name_hint=f"{b.var.name_hint}_p")
                            node_var = bb.emit(relax.TupleGetItem(tup_var, 1), name_hint=f"{b.var.name_hint}_an")
                            leaf_var = bb.emit(relax.TupleGetItem(tup_var, 2), name_hint=f"{b.var.name_hint}_al")
                            var_remap[b.var] = prim_var
                            out_var_for_tap = prim_var
                            aux_vars.append((kname, node_var, leaf_var, aux_meta))
                        else:
                            callee_gv = gv_remap.get(kname, gv)
                            new_call = relax.Call(val.op, [callee_gv, remapped_args], val.attrs, val.sinfo_args)
                            emitted = bb.emit(new_call, name_hint=b.var.name_hint)
                            var_remap[b.var] = emitted
                            out_var_for_tap = emitted
                        if cur_cidx in tap_by_call:
                            for vid in tap_by_call[cur_cidx]:
                                tapped_vars.append((vid, out_var_for_tap))
                    elif b.var == orig_ret_var and isinstance(val, relax.Tuple):
                        orig_prim_fields = [_remap_expr(f) for f in val.fields]
                        n_primary = len(orig_prim_fields)
                    else:
                        emitted = bb.emit(_remap_expr(val), name_hint=b.var.name_hint)
                        var_remap[b.var] = emitted

            if orig_prim_fields is None:
                orig_prim_fields = [_remap_expr(orig_ret_var)]
                n_primary = 1
            all_fields = list(orig_prim_fields)
            for _, tv in tapped_vars:
                all_fields.append(tv)
            for _, nv, lv, _ in aux_vars:
                all_fields.append(nv)
                all_fields.append(lv)
            out_gv = bb.emit_output(relax.Tuple(all_fields))
        bb.emit_func_output(out_gv)

    inst_mod = bb.get()

    @tvm.transform.module_pass(opt_level=pass_opt)
    def finish(m, _ctx):
        with target:
            return tvm.transform.Sequential(
                list(cuda_pipeline.dataflow_lower_passes(target))
                + list(cuda_pipeline.finalize_passes(target))
            )(m)

    with tvm.transform.PassContext(opt_level=pass_opt):
        executable = relax.build(inst_mod, target, relax_pipeline=finish)

    dev = example_inputs[0].device
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    vm = relax.VirtualMachine(executable, tvm.cuda(dev_id))
    vm_main = vm["main"]

    # Extract CUDA source for inspection
    def _cuda_src(module):
        stack, out = [module], []
        while stack:
            m = stack.pop()
            stack += list(getattr(m, "imports", None) or [])
            if "cuda" in str(getattr(m, "kind", "")):
                out.append(m.inspect_source())
        return "\n".join(out)

    inst_prog = InstrumentedTVMProgram(
        vm=vm,
        main_fn=vm_main,
        dev=dev,
        n_primary=n_primary,
        tap_names=[vid for vid, _ in tapped_vars],
        kernel_aux_specs=[(kname, meta) for kname, _, _, meta in aux_vars],
        lowered_instrumented=inst_mod,
        cuda_source=_cuda_src(executable.mod),
        compile_seconds=round(time.time() - t0, 2),
    )

    # Compile-time bitwise fidelity & deterministic non-negative aux check (fail-closed!)
    if verify_bitwise:
        with torch.no_grad():
            y_ref = compiled_tvm(*example_inputs)
            y_inst, aux_1 = inst_prog.run_with_aux(*example_inputs)
            y_inst2, aux_2 = inst_prog.run_with_aux(*example_inputs)
            ref_list = list(y_ref) if isinstance(y_ref, tuple) else [y_ref]
            inst_list = list(y_inst) if isinstance(y_inst, tuple) else [y_inst]
            if len(ref_list) != len(inst_list) or any(
                not torch.equal(a.to(dev), b.to(dev)) for a, b in zip(ref_list, inst_list)
            ):
                raise RuntimeError(
                    "Instrumented TVM program primary output is NOT bit-identical to the "
                    "original compiled program (fail-closed abort)"
                )
            for kn, (an1, al1, _) in (aux_1.get("kernel_aux") or {}).items():
                an2, al2, _ = aux_2["kernel_aux"][kn]
                if (
                    not bool((an1 >= 0).all().item())
                    or not bool((al1 >= 0).all().item())
                    or not torch.equal(an1, an2)
                    or not torch.equal(al1, al2)
                ):
                    raise RuntimeError(
                        f"Instrumented TVM aux buffers for kernel '{kn}' failed non-negativity "
                        f"or determinism check (fail-closed abort)"
                    )

    # Persist verified instrumented TVM library & metadata to cache_dir
    if inst_so_path and inst_meta_path:
        try:
            os.makedirs(os.path.dirname(inst_so_path), exist_ok=True)
            tmp_so = f"{inst_so_path}.tmp.{os.getpid()}.so"
            executable.export_library(tmp_so)
            os.replace(tmp_so, inst_so_path)
            tmp_md = f"{inst_meta_path}.tmp.{os.getpid()}"
            with open(tmp_md, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_primary": inst_prog.n_primary,
                        "tap_names": inst_prog.tap_names,
                        "kernel_aux_specs": inst_prog.kernel_aux_specs,
                        "compile_seconds": inst_prog.compile_seconds,
                    },
                    f,
                    indent=2,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_md, inst_meta_path)
        except Exception:
            pass
    return inst_prog


# --------------------------------------------------------------------------------------------
# 4. Instrumentation Plan & Runtime Certifier (Reusing BacksubAnalyzer)
# --------------------------------------------------------------------------------------------

@dataclass
class InstrumentationPlan:
    identical_units: Set[str]
    divergent_units: List[str]
    entry_taps: List[str]                          # canonical vids feeding divergent units from identical prefix
    entry_tap_calls: List[Tuple[str, int]]         # (vid, call_tir_idx) for TVM Relax tapping
    divergent_kernel_names: List[str]              # TVM PrimFunc names for TIR aux instrumentation
    unit_to_kernel: Dict[str, str]                 # unit.id -> unique TVM PrimFunc name (when unique)
    is_full_prefix_identical: bool = False


@dataclass
class RuntimeCertificationResult:
    output: Any                                    # exact primary output tensor(s) of program 2
    certified_bound: float                         # sound input-specific max |P2(x) - P1(x)| (or vs exact)
    per_output_bounds: List[Any]                   # per-element sound error tensor(s)
    status: str                                    # "verified" | "bounded" | "inconclusive"
    mode: str                                      # "tight" | "fast"
    exec_ms: float                                 # instrumented optimized program execution time (ms)
    cert_ms: float                                 # online bound computation time (ms)
    total_ms: float                                # exec_ms + cert_ms
    n_identical_skipped: int
    n_divergent_certified: int
    n_aux_kernels_used: int
    unit_reports: List[dict] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    detail: str = ""

    def summary(self) -> str:
        return (
            f"runtime_certify [{self.mode}]: {self.status.upper()} | "
            f"bound <= {self.certified_bound:.4e} | "
            f"exec={self.exec_ms:.2f}ms cert={self.cert_ms:.2f}ms total={self.total_ms:.2f}ms | "
            f"skipped={self.n_identical_skipped} div={self.n_divergent_certified} "
            f"aux_kernels={self.n_aux_kernels_used}"
        )


class _DummyPointDomain:
    """Minimal zero-radius domain wrapper around concrete `example_inputs` for offline
    graph extraction, matching, and `BacksubAnalyzer` template initialization."""

    def __init__(self, example_inputs: Sequence[Any]):
        self.lower = [x.detach().clone() for x in example_inputs]
        self.upper = [x.detach().clone() for x in example_inputs]

    def sample(self, batch_size: int, generator=None):
        return tuple(x.detach().clone() for x in self.lower)


class _RuntimeBacksubRunner(BacksubAnalyzer):
    """Subclass of `BacksubAnalyzer` that runs ONLY over the divergent subgraph anchored at
    concrete runtime boundary activations (`V = 0`) and fuses in-kernel auxiliary error bounds
    `aux_rho2` directly into `_injections`."""

    def __init__(self, template: BacksubAnalyzer, plan: InstrumentationPlan, mode: str = "tight"):
        # Shallow-share immutable compile-time structures (graph, match, oracle, spec cache, consts)
        self.m = template.m
        self.cfg = template.cfg
        self.domain = template.domain
        self.examples = template.examples
        self.dev = template.dev
        self.cdt = template.cdt
        self.tau = template.tau
        self.tol = template.tol
        self.max_rows = template.max_rows
        self.window = template.window
        self.prob = template.prob
        self.exact_ref = template.exact_ref
        self.lam = template.lam
        self.kappa = template.kappa
        self.st = template.st
        self.assumptions = set(template.assumptions)
        self.oracle = template.oracle
        self.k = template.k
        self.z_max = 0          # V = 0 at runtime: zonotopes not needed
        self.z_promote = 0
        self._zalloc = template._zalloc
        self.zv = {}
        self.zd = {KE1: {}, KE2: {}, KD: {}}
        self._spec_cache = template._spec_cache
        self.mix_idx = template.mix_idx
        self.unit_of = template.unit_of
        self._plan = plan
        self._rt_mode = mode
        self._const_c0 = template._rt_const_c0
        self._const_rng = template._rt_const_rng
        self._const_bnd = template._rt_const_bnd
        self._const_l2 = template._rt_const_l2
        self._rt_fast_l2 = True

    def _apply_eclipse_chain(self, cur_l2, M_init, start_vid, *, has_first_relu: bool,
                             max_blocks: int, get_l2, joint_steps: Optional[int] = None,
                             allow_wide_in: bool = True):
        # At runtime we certify a concrete point (V == 0), so skipping iterative
        # multi-block SDP pullback keeps the already-sound forward L2 bound at sub-second latency.
        return cur_l2

    def certify_online(self, inputs: Sequence[Any], aux: Dict[str, Any], y_out: Any):
        torch = _torch()
        t_start = time.perf_counter()

        # Fresh lightweight per-sample state seeded with pre-cached GPU constants
        self.c0 = dict(self._const_c0)
        self.rng = dict(self._const_rng)
        self.bnd = dict(self._const_bnd)
        self.l2 = dict(self._const_l2)
        self.l2_weighted = {}
        self.inj = {}
        self.ibnd = {}
        self.arng = {KE1: {}, KE2: {}, KD: {}}
        self._conv_src = {}
        self._lin_src = {}
        self._relu_src = {}
        self._res_block_src = {}
        self._stage_block_src = {}
        self._stage_relu_src = {}
        self._eclipse_blk = {}
        self._eclipse_relu = {}
        self._jcache = {}
        self._res = {}
        import collections
        self._contrib = collections.Counter()
        self.cut = {}
        self.reports = []
        self.stats = {"backsub_rows": 0, "backsub_seconds": 0.0}
        self._aux_used = 0
        self._cur_aux = aux

        # 1. Seed concrete runtime inputs (exact point: V = E1 = E2 = D = R64 = 0)
        for b in self.m.input_pairs:
            v = b.value_1
            idx = self.k.values[v].input_index
            x_t = inputs[idx].to(self.dev).double()
            self.c0[v] = x_t
            self.rng[v] = (x_t, x_t)
            z = torch.zeros((5,) + tuple(x_t.shape), dtype=torch.float64, device=self.dev)
            self.bnd[v] = z
            self.l2[v] = torch.zeros(5, dtype=torch.float64, device=self.dev)

        # 2. Seed tapped identical-prefix boundary activations as exact zero-error cuts!
        #    Soundness: P1_v(x) === P2_v(x) === y_hat bit-for-bit on the identical prefix, so
        #    defining the exact tail function F_tail starting from y_hat has 0 initial error.
        taps = aux.get("taps") or {}
        for v in self._plan.entry_taps:
            if v in taps:
                t_val = taps[v].to(self.dev).double()
                self.c0[v] = t_val
                self.rng[v] = (t_val, t_val)
                z = torch.zeros((5,) + tuple(t_val.shape), dtype=torch.float64, device=self.dev)
                self.bnd[v] = z
                self.l2[v] = torch.zeros(5, dtype=torch.float64, device=self.dev)
                self.cut[v] = True

        # 3. Execute ONLY the divergent units (identical prefix units are completely skipped!)
        out_vals = {b.value_1 for b, _ in self.m.output_pairs}
        skip_set = self._plan.identical_units if all(v in taps for v in self._plan.entry_taps) else set()
        n_skipped = 0
        n_div = 0
        with torch.no_grad():
            for u in self.m.units:
                if u.id in skip_set:
                    n_skipped += 1
                    continue
                n_div += 1
                self._unit_runtime(u, out_vals)

        per_out = []
        max_d = 0.0
        for b, _ in self.m.output_pairs:
            v = b.value_1
            self._ensure(v)
            d_t = self.bnd[v][KD]
            if not bool(torch.isfinite(d_t).all()):
                from .absint import InconclusiveError
                from .outcomes import Inconclusive
                raise InconclusiveError(
                    Inconclusive.BOUND_ABOVE_EPSILON,
                    f"certified runtime bound overflowed float64 (NaN/inf) at output {v}",
                )
            per_out.append(d_t)
            max_d = max(max_d, float(d_t.max().item()))
        cert_ms = (time.perf_counter() - t_start) * 1000.0
        return max_d, per_out, cert_ms, n_skipped, n_div, self._aux_used

    def _aux_rho2_for_unit(self, u):
        """If `u` corresponds to an instrumented TVM kernel with `(aux_node, aux_leaf)`,
        compute its exact outward-sound float64 per-element rounding bound."""
        kname = self._plan.unit_to_kernel.get(u.id)
        if not kname:
            return None
        kaux = (self._cur_aux.get("kernel_aux") or {}).get(kname)
        if kaux is None or len(u.outputs) != 1:
            return None
        aux_node, aux_leaf, meta = kaux
        out_vid = u.outputs[0].value_1
        y_ref = self.c0.get(out_vid)
        if y_ref is None:
            return None
        # Verify shape match (fail-closed)
        if tuple(aux_node.shape) != tuple(y_ref.shape):
            return None
        rho_aux = compute_aux_rho_bound(aux_node, aux_leaf, y_ref, meta)
        if rho_aux is not None:
            self._aux_used += 1
            self.assumptions.add(
                f"in-kernel auxiliary error accumulators ({kname}): non-negative float32 sums "
                "outwardly rounded by 1/(1 - gamma_{K+T+2}); primary kernel output bit-identical"
            )
        return rho_aux

    def _fast_rho1_from_aux(self, u, aux_leaf, meta):
        """Ultra-fast O(n_out) sound bound on Program 1's local rounding for a divergent
        reduction unit without re-executing `matmul`/`conv` on Program 1's interval:
          W1[o] = sum_k |w_{o,k} x^(1)_k| <= S_leaf_bar[o] + ||w_o||_2 * ||D_in||_2.
        """
        torch = _torch()
        if len(u.outputs) != 1 or len(u.canonical_nodes_1) == 0:
            return None
        # Find the single reduction node in u
        k = self.k
        reds = [k.nodes[nid] for nid in u.canonical_nodes_1
                if k.nodes[nid].op in ("matmul", "conv", "reduce_mean", "reduce_sum", "avg_pool")]
        if len(reds) != 1:
            return None
        rn = reds[0]
        fmt = fpm.FORMATS["float32"]
        u_eps, eta = fmt.u, fmt.eta
        K = max(int(meta.get("K", 1)), 1)
        T = max(int(meta.get("T", 1)), 1)
        if (K + T + 4) * u_eps >= 0.5:
            return None
        g_sum = fmt.gamma(K + T + 2)
        W2 = aux_leaf.double().clamp(min=0.0) / (1.0 - g_sum) + K * eta

        # Account for input discrepancy D_in between P1 and P2
        inp0 = rn.inputs[0]
        d_in_l2 = float(self._l2_of(inp0)[KD].item()) if inp0 is not None else 0.0
        extra_w = 0.0
        if d_in_l2 > 0.0:
            if rn.op == "matmul" and k.values[rn.inputs[1]].kind == "const":
                W_m = self.c0[rn.inputs[1]].double()
                wn = W_m.norm(dim=-2) * (1.0 + 1e-11)
                extra_w = (wn * d_in_l2).reshape(W2.shape)
            elif rn.op == "reduce_mean":
                extra_w = math.sqrt(K) * d_in_l2
            else:
                return None
        W1 = W2 + extra_w
        g_k = fmt.gamma(K + 1)
        products = rn.op in ("matmul", "conv")
        # Sound upper bound over ANY summation tree of K leaves with total |leaf| sum <= W1
        rho1 = u_eps * (1.0 + g_k) * (K * W1 + K * K * eta) + (2 * K if products else K) * eta
        if products:
            rho1 = rho1 + u_eps * W1
        out_vid = u.outputs[0].value_1
        y_abs = self.c0[out_vid].double().abs()
        epilogue = str(meta.get("epilogue", "none"))
        div_const = float(meta.get("div_const", 1.0))
        if epilogue == "div" and div_const > 0.0:
            rho1 = rho1 / div_const + 2.01 * u_eps * y_abs + 2.0 * eta
        elif epilogue == "add":
            rho1 = rho1 + u_eps * y_abs + eta
        return (rho1 * fpm.SAFETY).reshape(self.c0[out_vid].shape)

    def _injections(self, u):
        torch = _torch()
        rho_aux2 = self._aux_rho2_for_unit(u)
        if self._rt_mode == "fast" and rho_aux2 is not None and not self.exact_ref:
            kname = self._plan.unit_to_kernel.get(u.id)
            _, aux_leaf, meta = (self._cur_aux.get("kernel_aux") or {})[kname]
            rho1_fast = self._fast_rho1_from_aux(u, aux_leaf, meta)
            if rho1_fast is not None:
                v = u.outputs[0].value_1
                shp = tuple(self.k.values[v].shape)
                I = torch.zeros((5,) + shp, dtype=torch.float64, device=self.dev)
                I[KE1] = rho1_fast
                I[KE2] = rho_aux2
                I[KD] = rho1_fast + rho_aux2
                I[K64] = self._ref_rho64(u)[v]
                return {v: I}

        # Reuse exact BacksubAnalyzer._injections and tighten KE2 with in-kernel rho_aux2!
        inj = super()._injections(u)
        if rho_aux2 is not None and len(u.outputs) == 1:
            v = u.outputs[0].value_1
            I = inj[v]
            I[KE2] = torch.minimum(I[KE2], rho_aux2)
            if not self.exact_ref:
                I[KD] = torch.minimum(I[KD], I[KE1] + I[KE2])
            else:
                I[KD] = torch.minimum(I[KD], I[KE2])
        return inj

    def _unit_runtime(self, u, out_vals):
        """Lightweight runtime unit transfer: exact concrete point evaluation + auxiliary-fused
        injections, skipping expensive domain-wide backsub unless needed."""
        torch = _torch()
        k = self.k
        for b in u.inputs:
            self._ensure(b.value_1)
        for nid in u.canonical_nodes_1:
            n = k.nodes[nid]
            for i in n.inputs:
                if i is not None:
                    self._ensure(i)
            ins_c = [self.c0[i] if i is not None else None for i in n.inputs]
            ins_r = [self._exact_range_any(i) if i is not None else None for i in n.inputs]
            c = self.eval64(k, n, ins_c)
            self.c0[n.outputs[0]] = c
            self.rng[n.outputs[0]] = self.ibp(k, n, ins_r, ins_c, c)
        inj = self._injections(u)
        for b in u.outputs:
            self.inj[b.value_1] = inj[b.value_1]
        fwd = self._forward_unit(u, inj)
        mixing = any(k.nodes[n].op in ("matmul", "conv", "reduce_sum", "reduce_mean", "avg_pool")
                     for n in u.canonical_nodes_1)
        rep = {"unit": u.id, "ops_1": list(u.ops_1), "ops_2": list(u.ops_2), "outputs": []}
        for b in u.outputs:
            v = b.value_1
            if fwd.get(v) is None:
                self.bnd[v] = None
                continue
            B = fwd[v]
            if v in self.l2:
                B = self._cap_by_l2(B, self.l2[v])
            else:
                B[KD] = torch.minimum(B[KD], B[KE1] + B[KE2])
            if not self.exact_ref and bool((B[KD] == 0.0).all()):
                e_min = torch.minimum(B[KE1], B[KE2])
                B[KE1] = e_min
                B[KE2] = e_min
                if v in self.l2:
                    le_min = torch.minimum(self.l2[v][KE1], self.l2[v][KE2])
                    self.l2[v][KE1] = le_min
                    self.l2[v][KE2] = le_min
                    self.l2[v][KD] = 0.0
            self.bnd[v] = B
            # In "tight" mode, run exact backsub/neurodiff_backsub on final outputs (skip if >4096 rows, e.g. LLM vocab logits)
            if self._rt_mode == "tight" and (v in out_vals) and not self.cut.get(v) and B[KD].numel() <= 4096:
                B = self._tighten(v, B, final=True)
                if v in self.l2:
                    B = self._cap_by_l2(B, self.l2[v])
                self.bnd[v] = B
            c = self.c0[v].double()
            rep["outputs"].append({
                "value": v, "D": float(B[KD].max()),
                "E1": float(B[KE1].max()), "E2": float(B[KE2].max()),
                "V": float(B[KV].max()), "inj_D": float(inj[v][KD].max()),
                "center_mag": float(c.abs().max()),
            })
        self.reports.append(rep)


class RuntimeCertifier:
    """Compiler-Instrumented Runtime Numerical Error Certifier.

    Usage:
        rt = RuntimeCertifier(p1, p2, example_inputs, configure={"epsilon": 1e-3})
        res = rt.certify_sample(*x, mode="tight")
        print(res.summary())
    """

    def __init__(
        self,
        program_1: Any,
        program_2: Any,
        example_inputs: Sequence[Any],
        configure: Any = None,
        *,
        instrument_kernels: bool = True,
        verify_bitwise: bool = True,
    ):
        self.program_1 = program_1
        self.program_2 = program_2
        self.example_inputs = tuple(example_inputs)
        cfg_dict = dict(configure) if isinstance(configure, dict) else {}
        if isinstance(configure, CertifierConfig):
            base_cfg = dataclasses.replace(configure, example_inputs=self.example_inputs)
        else:
            cfg_dict.setdefault("example_inputs", self.example_inputs)
            cfg_dict.setdefault("zonotope_generators", 0)
            base_cfg = CertifierConfig.from_any(cfg_dict)
        self.config = base_cfg
        self.instrument_kernels = bool(instrument_kernels)
        self.verify_bitwise = bool(verify_bitwise)

        t0 = time.time()
        dom = _DummyPointDomain(self.example_inputs)
        self._static_cert = TensorProgramCertifier(program_1, program_2, dom, self.config)
        self.match: MatchResult = self._static_cert.match()
        if not self.match.complete:
            raise RuntimeError(
                f"Cannot build RuntimeCertifier: programs are not completely matched "
                f"({len(self.match.unmatched)} unmatched regions)"
            )
        cfg_dev = dataclasses.replace(
            self.config,
            device=self._static_cert._device(),
            reference="exact" if self.config.reference == "exact" else "program_1",
        )
        self._template = BacksubAnalyzer(self.match, dom, cfg_dev, self.example_inputs)
        self._prepare_template_consts()
        self.plan = self._build_instrumentation_plan()
        self.instrumented_p2: Optional[InstrumentedTVMProgram] = None
        self._setup_instrumentation()
        self._fast_chain = self._compile_fast_chain()
        self._fast_chain_mapped = None
        self._fast_chain_cuda_lib = None
        self._fast_chain_fused = None
        self._norm_cert = None
        if not self.plan.is_full_prefix_identical:
            from .fast_cert import CompiledNormCertifier, MappedPinnedScalar
            if self._fast_chain is not None:
                self._fast_chain_mapped = MappedPinnedScalar()
                from .fast_cuda import get_fast_cuda_lib
                self._fast_chain_cuda_lib = get_fast_cuda_lib()
                self._fast_chain_fused = self._build_fused_mean_fc_spec()
            elif (
                self.instrumented_p2 is None
                or not getattr(self.instrumented_p2, "kernel_aux_specs", None)
                or len(self.plan.divergent_units) > 10
            ):
                nc = CompiledNormCertifier(self)
                if nc.ok:
                    self._norm_cert = nc
        self.prepare_seconds = round(time.time() - t0, 2)

    def _prepare_template_consts(self):
        """Pre-load all constant tensors & graph metadata on GPU once at compile time."""
        torch = _torch()
        tpl = self._template
        tpl._seed_inputs()
        mix = 0
        tpl.mix_idx = {}
        for u in self.match.units:
            if any(tpl.k.nodes[n].op in ("matmul", "conv", "reduce_sum", "reduce_mean", "avg_pool")
                   for n in u.canonical_nodes_1):
                mix += 1
            tpl.mix_idx[u.id] = mix
            for b in u.outputs:
                tpl.unit_of[b.value_1] = u
        # Pre-populate all graph constants on GPU
        for vid, v in tpl.k.values.items():
            if v.kind == "const" and vid not in tpl.c0:
                tpl._ensure(vid)
        tpl._rt_const_c0 = {vid: t for vid, t in tpl.c0.items() if tpl.k.values[vid].kind == "const"}
        tpl._rt_const_rng = {vid: r for vid, r in tpl.rng.items() if tpl.k.values[vid].kind == "const"}
        tpl._rt_const_bnd = {vid: b for vid, b in tpl.bnd.items() if tpl.k.values[vid].kind == "const"}
        tpl._rt_const_l2 = {vid: l for vid, l in tpl.l2.items() if tpl.k.values[vid].kind == "const"}

    def _build_instrumentation_plan(self) -> InstrumentationPlan:
        """Statically partition matched units into bitwise-identical prefix vs. divergent
        subgraph, and map entry taps & divergent kernels to TVM Relax `call_tir` sites."""
        torch = _torch()
        tpl = self._template
        identical: Set[str] = set()
        divergent: List[str] = []
        val_zero_d: Dict[str, bool] = {}
        for b in self.match.input_pairs:
            val_zero_d[b.value_1] = (not tpl.exact_ref)
        for vid, v in tpl.k.values.items():
            if v.kind == "const":
                val_zero_d[vid] = True

        # Temporarily populate zero bnd[KD] on identical inputs so `_relational_zero(u)` works statically
        saved_bnd = dict(tpl.bnd)
        zero_scalar = torch.zeros((5, 1), dtype=torch.float64, device=tpl.dev)
        one_scalar = torch.ones((5, 1), dtype=torch.float64, device=tpl.dev)
        for u in self.match.units:
            for b in u.inputs:
                v = b.value_1
                tpl.bnd[v] = zero_scalar if val_zero_d.get(v, False) else one_scalar
            is_id = (not tpl.exact_ref) and all(val_zero_d.get(b.value_1, False) for b in u.inputs) and tpl._relational_zero(u)
            if is_id:
                identical.add(u.id)
                for b in u.outputs:
                    val_zero_d[b.value_1] = True
            else:
                divergent.append(u.id)
                for b in u.outputs:
                    val_zero_d[b.value_1] = False
        tpl.bnd = saved_bnd

        # Minimal entry taps: outputs of identical units directly consumed by a divergent unit
        div_set = set(divergent)
        entry_taps: List[str] = []
        seen_taps: Set[str] = set()
        for u in self.match.units:
            if u.id not in div_set:
                continue
            for b in u.inputs:
                v = b.value_1
                if v in seen_taps or tpl.k.values[v].kind == "const":
                    continue
                prod_u = tpl.unit_of.get(v)
                if prod_u is not None and prod_u.id in identical:
                    seen_taps.add(v)
                    entry_taps.append(v)

        # Map entry taps & divergent units to TVM Relax call_tir indices / PrimFunc names
        entry_tap_calls: List[Tuple[str, int]] = []
        div_knames: List[str] = []
        unit_to_kernel: Dict[str, str] = {}

        if getattr(self.program_2, "compiler", None) == "tvm":
            lowered = (getattr(self.program_2, "meta", None) or {}).get("tvm_lowered")
            if lowered is not None:
                calls = _map_relax_calls_to_graph(self.match.graph_2, lowered)
                # Map canonical vid -> source2 node -> tvm_kernels -> call_tir index
                st = tpl.st
                kname_to_calls: Dict[str, List[dict]] = {}
                for c in calls:
                    if not c["pure_const"]:
                        kname_to_calls.setdefault(c["kname"], []).append(c)

                def _resolve_val_call_idx(canon_vid: str) -> Optional[int]:
                    # Find producer unit & its canonical_2 origins -> src_2 node -> tvm_kernels
                    pu = tpl.unit_of.get(canon_vid)
                    if pu is None:
                        return None
                    out_shp = tuple(tpl.k.values[canon_vid].shape)
                    cand_names = []
                    for nid2 in pu.canonical_nodes_2:
                        cn2 = self.match.canonical_2.nodes[nid2]
                        for oid in cn2.meta.get("origins", ()):
                            sn2 = st.src[2].nodes.get(oid)
                            if sn2 is not None:
                                imp = sn2.meta.get("impl") or {}
                                for kn in imp.get("tvm_kernels") or ():
                                    if kn not in cand_names:
                                        cand_names.append(kn)
                    # Prefer a unique call matching out_shape
                    matching = []
                    for kn in cand_names:
                        for c in kname_to_calls.get(kn, ()):
                            if c["out_shape"] == out_shp:
                                matching.append(c["idx"])
                    if len(matching) == 1:
                        return matching[0]
                    # If multiple share shape (e.g., fused conv+bn+add+relu interval), pick the last
                    # producer call matching shape that feeds a downstream divergent kernel!
                    if matching:
                        return max(matching)
                    return None

                for vid in entry_taps:
                    cidx = _resolve_val_call_idx(vid)
                    if cidx is not None:
                        entry_tap_calls.append((vid, cidx))

                for u in self.match.units:
                    if u.id not in div_set:
                        continue
                    out_shp = tuple(tpl.k.values[u.outputs[0].value_1].shape) if u.outputs else None
                    # Collect tvm_kernels for this unit's canonical_2 nodes
                    knames_u = []
                    for nid2 in u.canonical_nodes_2:
                        cn2 = self.match.canonical_2.nodes[nid2]
                        for oid in cn2.meta.get("origins", ()):
                            sn2 = st.src[2].nodes.get(oid)
                            if sn2 is not None:
                                imp = sn2.meta.get("impl") or {}
                                for kn in imp.get("tvm_kernels") or ():
                                    if kn not in knames_u:
                                        knames_u.append(kn)
                    # Match unique kernel with matching output shape (for multi-kernel interval on parameterless ops like mean)
                    if len(knames_u) == 1:
                        kn = knames_u[0]
                        unit_to_kernel[u.id] = kn
                        if kn not in div_knames:
                            div_knames.append(kn)
                    elif out_shp is not None:
                        exact_kn = [
                            kn for kn in knames_u
                            if any(c["out_shape"] == out_shp for c in kname_to_calls.get(kn, ()))
                        ]
                        if len(exact_kn) == 1:
                            kn = exact_kn[0]
                            unit_to_kernel[u.id] = kn
                            if kn not in div_knames:
                                div_knames.append(kn)

        return InstrumentationPlan(
            identical_units=identical,
            divergent_units=divergent,
            entry_taps=entry_taps,
            entry_tap_calls=entry_tap_calls,
            divergent_kernel_names=div_knames,
            unit_to_kernel=unit_to_kernel,
            is_full_prefix_identical=(len(divergent) == 0),
        )

    def _setup_instrumentation(self):
        if getattr(self.program_2, "compiler", None) == "tvm" and self.instrument_kernels:
            aux_targets = self.plan.divergent_kernel_names
            if not self.plan.entry_tap_calls and not aux_targets:
                self.instrumented_p2 = None
                return
            self.instrumented_p2 = instrument_tvm_program(
                self.program_2,
                self.plan.entry_tap_calls,
                aux_targets,
                self.example_inputs,
                verify_bitwise=self.verify_bitwise,
            )

    def _compile_fast_chain(self) -> Optional[List[dict]]:
        """Pre-compile a zero-overhead GPU-tensor fast certification chain for linear/reduction
        divergent tails (e.g., `reduce_mean -> reshape -> matmul+add`) whose kernels emit
        in-kernel `(aux_node, aux_leaf)`. Returns `None` (falling back to `_RuntimeBacksubRunner`)
        if any divergent unit is not directly supported."""
        if (self.instrumented_p2 is None or self._template.exact_ref
                or not self.plan.divergent_units
                or len(self.plan.entry_taps) != len(self.plan.entry_tap_calls)):
            return None
        aux_kset = {kn for kn, _ in self.instrumented_p2.kernel_aux_specs}
        tpl = self._template
        k = tpl.k
        div_set = set(self.plan.divergent_units)
        out_vids = {b.value_1 for b, _ in self.match.output_pairs}
        chain = []
        for u in self.match.units:
            if u.id not in div_set:
                continue
            if len(u.outputs) != 1:
                return None
            out_v = u.outputs[0].value_1
            ops = [k.nodes[nid].op for nid in u.canonical_nodes_1]
            # Case A: pure shape/view op (reshape / cast / slice / permute)
            if len(ops) == 1 and ops[0] in ("reshape", "cast"):
                n0 = k.nodes[u.canonical_nodes_1[0]]
                chain.append({
                    "kind": "view", "unit": u.id, "in_v": n0.inputs[0], "out_v": out_v,
                    "shape": tuple(k.values[out_v].shape),
                })
                continue
            # Case B: instrumented reduction unit (reduce_mean or matmul[+const add])
            kname = self.plan.unit_to_kernel.get(u.id)
            if kname not in aux_kset:
                return None
            reds = [k.nodes[nid] for nid in u.canonical_nodes_1
                    if k.nodes[nid].op in ("matmul", "reduce_mean")]
            others = [k.nodes[nid] for nid in u.canonical_nodes_1 if k.nodes[nid] not in reds]
            if len(reds) != 1:
                return None
            # Only allow optional constant bias add alongside matmul
            for on in others:
                if on.op != "add" or sum(i is not None and k.values[i].kind != "const" for i in on.inputs) != 1:
                    return None
            rn = reds[0]
            if rn.op == "reduce_mean":
                in_v = rn.inputs[0]
                axes = rn.attrs.get("axes")
                keepdim = bool(rn.attrs.get("keepdim", False))
                in_shp = tuple(k.values[in_v].shape)
                out_shp = tuple(k.values[out_v].shape)
                K_cnt = int(np.prod(in_shp)) // max(int(np.prod(out_shp)), 1)
                chain.append({
                    "kind": "reduce_mean", "unit": u.id, "kname": kname,
                    "in_v": in_v, "out_v": out_v, "axes": axes, "keepdim": keepdim,
                    "K": K_cnt, "out_shape": out_shp, "is_final": out_v in out_vids,
                })
            elif rn.op == "matmul" and k.values[rn.inputs[1]].kind == "const":
                in_v = rn.inputs[0]
                W = tpl.c0[rn.inputs[1]].double()
                wn = W.norm(dim=-2) * (1.0 + 1e-11)
                W_abs = W.abs()
                chain.append({
                    "kind": "matmul", "unit": u.id, "kname": kname,
                    "in_v": in_v, "out_v": out_v, "wn": wn, "W_abs": W_abs,
                    "wn_f32": (wn * 1.00001).float().contiguous(),
                    "W_abs_f32": (W_abs * 1.00001).float().contiguous(),
                    "out_shape": tuple(k.values[out_v].shape), "is_final": out_v in out_vids,
                })
            else:
                return None
        return chain

    def _build_fused_mean_fc_spec(self) -> Optional[dict]:
        """Detect the 3-step `reduce_mean(axes=(2,3)) -> view -> matmul(+add)` CNN tail
        and pre-allocate a persistent per-logit bound buffer for 1-launch C++/CUDA fusion."""
        torch = _torch()
        chain = self._fast_chain
        if not chain or len(chain) != 3 or len(self.match.output_pairs) != 1:
            return None
        s0, s1, s2 = chain
        if s0["kind"] != "reduce_mean" or s1["kind"] != "view" or s2["kind"] != "matmul" or not s2["is_final"]:
            return None
        axes = tuple(s0["axes"] or ())
        if axes not in ((2, 3), (-2, -1)):
            return None
        in_shp = tuple(self._template.k.values[s0["in_v"]].shape)
        out_shp = tuple(s2["out_shape"])
        if len(in_shp) != 4 or in_shp[0] != 1 or len(out_shp) != 2 or out_shp[0] != 1:
            return None
        C_in = int(in_shp[1])
        S_sp = int(in_shp[2] * in_shp[3])
        N_out = int(out_shp[1])
        wn_f32 = s2["wn_f32"].reshape(-1).contiguous()
        if int(wn_f32.numel()) != N_out or not wn_f32.is_cuda:
            return None
        out_pl = torch.empty((N_out,), dtype=torch.float32, device=wn_f32.device)
        return {
            "in_v": s0["in_v"],
            "k_mean": s0["kname"],
            "k_fc": s2["kname"],
            "C_in": C_in,
            "S_sp": S_sp,
            "N_out": N_out,
            "out_shape": out_shp,
            "wn_f32": wn_f32,
            "out_pl": out_pl,
            "out_v": s2["out_v"],
        }

    def _run_fast_chain(self, aux: Dict[str, Any], y_out: Any):
        """Ultra-low-overhead GPU certification directly over the pre-compiled divergent chain.
        Eliminates intermediate CPU-GPU synchronizations by running in outward-rounded float32
        and performing a single zero-copy max read at the end (fail-closed on NaN/inf)."""
        torch = _torch()
        t0 = time.perf_counter()
        taps = aux.get("taps") or {}
        kaux = aux.get("kernel_aux") or {}
        fmt = fpm.FORMATS["float32"]
        u_eps, eta = fmt.u, fmt.eta
        # Outward rounding margin for FP32 bound arithmetic (covers ~20 FP32 ops cleanly)
        f32_safe = float(fpm.SAFETY) * 1.0001

        # Ultra-fast 1-launch C++/CUDA fused path for `reduce_mean -> view -> matmul(+add)` (~20 us)
        spec = self._fast_chain_fused
        lib = self._fast_chain_cuda_lib
        mapped = self._fast_chain_mapped
        if spec is not None and lib is not None and mapped is not None and mapped.ok:
            taps_m = taps.get(spec["in_v"])
            km_entry = kaux.get(spec["k_mean"])
            kf_entry = kaux.get(spec["k_fc"])
            y_obs = y_out[0] if isinstance(y_out, tuple) else y_out
            if taps_m is not None and km_entry is not None and kf_entry is not None and y_obs.is_cuda:
                an_m, al_m, meta_m = km_entry
                an_f, al_f, meta_f = kf_entry
                C_in, S_sp, N_out = spec["C_in"], spec["S_sp"], spec["N_out"]
                K_m = max(int(meta_m.get("K", 1)), 1)
                T_m = max(int(meta_m.get("T", 1)), 1)
                K_f = max(int(meta_f.get("K", 1)), 1)
                T_f = max(int(meta_f.get("T", 1)), 1)
                if (
                    K_m >= S_sp and K_f >= C_in
                    and str(meta_m.get("epilogue", "none")) == "div"
                    and abs(float(meta_m.get("div_const", 0.0)) - float(S_sp)) < 1e-6
                    and not bool(meta_m.get("has_products", False))
                    and bool(meta_f.get("has_products", True))
                    and (K_m + T_m + 4) * u_eps < 0.5
                    and (K_f + T_f + 4) * u_eps < 0.5
                    and taps_m.dtype == torch.float32 and y_obs.dtype == torch.float32
                ):
                    t_c = taps_m if taps_m.is_contiguous() else taps_m.contiguous()
                    anm_c = an_m if (an_m.is_contiguous() and an_m.dtype == torch.float32) else an_m.float().contiguous()
                    alm_c = al_m if (al_m.is_contiguous() and al_m.dtype == torch.float32) else al_m.float().contiguous()
                    anf_c = an_f if (an_f.is_contiguous() and an_f.dtype == torch.float32) else an_f.float().contiguous()
                    alf_c = al_f if (al_f.is_contiguous() and al_f.dtype == torch.float32) else al_f.float().contiguous()
                    yo_c = y_obs if y_obs.is_contiguous() else y_obs.contiguous()
                    g_sum_m = fmt.gamma(K_m + T_m + 2)
                    g_sum_f = fmt.gamma(K_f + T_f + 2)
                    g_c = fmt.gamma(C_in + 4)
                    l2_safe = (1.0 / math.sqrt(max(1.0 - g_c, 0.5))) * 1.0001
                    has_bias = 1 if str(meta_f.get("epilogue", "none")) == "add" else 0
                    out_pl = spec["out_pl"]
                    stream_ptr = torch.cuda.current_stream(y_obs.device).cuda_stream
                    seq = mapped.next_seq()
                    max_d = float(lib.launch_fast_chain_mean_fc(
                        anm_c.data_ptr(), alm_c.data_ptr(), t_c.data_ptr(), C_in, S_sp,
                        float(K_m), float(K_m + T_m), 1.0 / (1.0 - g_sum_m), u_eps, eta,
                        fmt.gamma(K_m + T_m + 1), fmt.gamma(K_m + 1), f32_safe, l2_safe,
                        anf_c.data_ptr(), alf_c.data_ptr(), yo_c.data_ptr(), spec["wn_f32"].data_ptr(),
                        N_out, float(K_f), float(K_f + T_f), 1.0 / (1.0 - g_sum_f),
                        fmt.gamma(K_f + T_f + 1), fmt.gamma(K_f + 1), has_bias,
                        out_pl.data_ptr(), mapped.dev_ptr_val, mapped.host_ptr_val, seq, stream_ptr,
                    ))
                    if math.isfinite(max_d):
                        cert_ms = (time.perf_counter() - t0) * 1000.0
                        return (
                            max_d,
                            [out_pl.reshape(spec["out_shape"])],
                            cert_ms,
                            len(self.plan.identical_units),
                            len(self.plan.divergent_units),
                            2,
                        )
                    return None

        vals: Dict[str, Any] = {v: taps[v] for v in self.plan.entry_taps if v in taps}
        d_map: Dict[str, Any] = {
            v: torch.zeros(t.shape, dtype=torch.float32, device=t.device) for v, t in vals.items()
        }
        prim_outs = list(y_out) if isinstance(y_out, tuple) else [y_out]
        final_out_map = {b.value_1: prim_outs[i] for i, (b, _) in enumerate(self.match.output_pairs)}

        n_aux_used = 0
        for step in self._fast_chain:
            kind = step["kind"]
            out_v = step["out_v"]
            if kind == "view":
                in_v = step["in_v"]
                if in_v in vals:
                    vals[out_v] = vals[in_v].reshape(step["shape"])
                d_map[out_v] = d_map[in_v].reshape(step["shape"])
                continue

            aux_node, aux_leaf, meta = kaux[step["kname"]]
            K = max(int(meta.get("K", 1)), 1)
            T = max(int(meta.get("T", 1)), 1)
            if (K + T + 4) * u_eps >= 0.5:
                return None

            in_v = step["in_v"]
            d_in = d_map[in_v]
            if out_v in final_out_map:
                y_obs = final_out_map[out_v]
            elif kind == "reduce_mean":
                axes = step["axes"]
                y_obs = vals[in_v].mean(dim=axes, keepdim=step["keepdim"]) if axes is not None else vals[in_v].mean()
                vals[out_v] = y_obs
            else:
                return None

            g_sum = fmt.gamma(K + T + 2)
            inv_d = 1.0 / (1.0 - g_sum)
            g_red = fmt.gamma(K + T + 1)
            g_k = fmt.gamma(K + 1)
            has_prod = bool(meta.get("has_products", kind == "matmul"))
            ep = str(meta.get("epilogue", "none"))
            div_c = float(meta.get("div_const", float(step.get("K", 1))))

            # Compute W2 and rho2 directly on GPU in outward-rounded float32 (zero CPU-GPU syncs!)
            W2 = aux_leaf.float().clamp(min=0.0) * inv_d + (K * eta)
            S_node = aux_node.float().clamp(min=0.0) * inv_d + ((K + T) * eta)
            rho2_core = (u_eps * (1.0 + g_red)) * S_node + ((u_eps * W2 + 2.0 * K * eta) if has_prod else (K * eta))
            if ep == "div" and div_c > 0.0:
                rho2 = (rho2_core * (1.0 / div_c) + (2.01 * u_eps) * y_obs.float().abs() + 2.0 * eta) * f32_safe
            elif ep == "add":
                rho2 = (rho2_core + u_eps * y_obs.float().abs() + eta) * f32_safe
            else:
                rho2 = rho2_core * f32_safe
            n_aux_used += 1

            if kind == "reduce_mean":
                axes = step["axes"]
                d_prop = (d_in.mean(dim=axes, keepdim=step["keepdim"]) if axes is not None else d_in.mean())
                extra_w = (d_in.sum(dim=axes, keepdim=step["keepdim"]) if axes is not None else d_in.sum())
                W1 = W2 + extra_w
                rho1_sum = (u_eps * (1.0 + g_k) * K) * W1 + (u_eps * (1.0 + g_k) * K * K + K) * eta
                inv_div = 1.0 / max(div_c, 1.0)
                y1_abs = y_obs.float().abs() + d_prop + rho2 + rho1_sum * inv_div
                rho1 = (rho1_sum * inv_div + (2.01 * u_eps) * y1_abs + 2.0 * eta) * f32_safe
                d_map[out_v] = d_prop + rho1 + rho2
            elif kind == "matmul":
                # Keep d_in_l2 as a 0-D GPU tensor: zero CPU-GPU sync!
                d_in_l2 = torch.linalg.vector_norm(d_in)
                wn_s = (step["wn_f32"] * d_in_l2).reshape(step["out_shape"])
                d_prop = torch.minimum(torch.matmul(d_in, step["W_abs_f32"]), wn_s)
                W1 = W2 + wn_s
                rho1_sum = ((u_eps * (1.0 + g_k) * K + u_eps) * W1) + ((u_eps * (1.0 + g_k) * K * K + 2.0 * K) * eta)
                if ep == "add":
                    y1_abs = y_obs.float().abs() + d_prop + rho2 + rho1_sum
                    rho1 = (rho1_sum + u_eps * y1_abs + eta) * f32_safe
                else:
                    rho1 = rho1_sum * f32_safe
                d_map[out_v] = d_prop + rho1 + rho2

        per_out = [d_map[b.value_1] for b, _ in self.match.output_pairs]
        # Single zero-copy max read (also checks NaN/inf fail-closed!)
        mapped = getattr(self, "_fast_chain_mapped", None)
        max_d = 0.0
        if mapped is not None and mapped.ok and len(per_out) == 1 and per_out[0].is_cuda:
            from .fast_cert import _get_triton_norm_kernels
            kerns = _get_triton_norm_kernels()
            if kerns is not None:
                tc = per_out[0].contiguous().reshape(-1)
                N = int(tc.numel())
                mapped.reset()
                BLOCK = 1024 if N >= 1024 else max(32, 1 << (N - 1).bit_length())
                kerns["max_f32"][((N + BLOCK - 1) // BLOCK,)](
                    tc, mapped.dev_tensor, N, BLOCK=BLOCK, num_warps=4
                )
                torch.cuda.synchronize(tc.device)
                max_d = mapped.read_float_from_bits()
                if not math.isfinite(max_d):
                    return None
            else:
                max_d = float(per_out[0].max().item())
                if not math.isfinite(max_d):
                    return None
        else:
            for t in per_out:
                if not bool(torch.isfinite(t).all()):
                    return None
                max_d = max(max_d, float(t.max().item()))
        cert_ms = (time.perf_counter() - t0) * 1000.0
        return max_d, per_out, cert_ms, len(self.plan.identical_units), len(self.plan.divergent_units), n_aux_used

    def certify_sample(
        self,
        *inputs,
        mode: str = "tight",
        sync_cuda: bool = True,
        return_per_logit: bool = False,
    ) -> RuntimeCertificationResult:
        """Execute the instrumented optimized program on concrete `inputs` and compute a
        sound input-specific numerical error bound `D(x)` reusing our existing bound engine.

        `mode`:
          - `"tight"`: combines in-kernel auxiliary error bounds with exact point-anchored
            `BacksubAnalyzer` (`SumTree` + `_signed_core` + `backsub`) on the divergent tail.
          - `"fast"`: ultra-low-overhead O(n_out) online certification using in-kernel
            `(aux_node, aux_leaf)` directly without re-running `matmul`/`conv` on side 1.
        """
        torch = _torch()
        use_cuda = any(getattr(x, "is_cuda", False) for x in inputs)

        # Ultra-low-overhead concurrent stream path for CompiledNormCertifier (mode="fast"):
        # overlaps the 1-SM input-norm micro-kernel on a dedicated non-blocking CUDA stream
        # with primary model execution (~4-8 us total added wall-clock overhead!).
        if (
            mode == "fast"
            and not self.plan.is_full_prefix_identical
            and self._fast_chain is None
            and self._norm_cert is not None
            and use_cuda
            and self._norm_cert.can_async(inputs)
        ):
            if sync_cuda:
                torch.cuda.synchronize()
            t_c0 = time.perf_counter()
            async_state = self._norm_cert.launch_async(inputs, wait_default_stream=(not sync_cuda))
            t_launch_ms = (time.perf_counter() - t_c0) * 1000.0

            t_exec0 = time.perf_counter()
            if self.instrumented_p2 is not None:
                y_out, aux = self.instrumented_p2.run_with_aux(*inputs)
            else:
                with torch.no_grad():
                    y_out = self.program_2(*inputs)
            if sync_cuda:
                torch.cuda.synchronize()
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0

            t_c1 = time.perf_counter()
            async_res = self._norm_cert.finish_async(async_state, y_out, return_per_logit=return_per_logit)
            t_finish_ms = (time.perf_counter() - t_c1) * 1000.0
            if async_res is not None:
                max_d, per_out = async_res
                cert_ms = t_launch_ms + t_finish_ms
                eps = self.config.epsilon
                if eps is not None:
                    status = "verified" if max_d <= eps else "inconclusive"
                    detail = "" if max_d <= eps else f"runtime bound {max_d:.4e} > epsilon {eps:g}"
                else:
                    status = "bounded"
                    detail = ""
                return RuntimeCertificationResult(
                    output=y_out,
                    certified_bound=max_d,
                    per_output_bounds=per_out,
                    status=status,
                    mode=mode,
                    exec_ms=exec_ms,
                    cert_ms=cert_ms,
                    total_ms=exec_ms + cert_ms,
                    n_identical_skipped=len(self.plan.identical_units),
                    n_divergent_certified=len(self.plan.divergent_units),
                    n_aux_kernels_used=0,
                    assumptions=sorted(
                        set(self._template.assumptions)
                        | {"compiled scalar norm-envelope online certifier (monotone O(1) LUT + exact operator norms)"}
                    ),
                    detail=detail,
                )
            # Non-finite fallback: run full sync path below
            aux = {"taps": {}, "kernel_aux": {}}
        else:
            if sync_cuda and use_cuda:
                torch.cuda.synchronize()
            t_exec0 = time.perf_counter()
            if self.instrumented_p2 is not None:
                y_out, aux = self.instrumented_p2.run_with_aux(*inputs)
            else:
                with torch.no_grad():
                    y_out = self.program_2(*inputs)
                aux = {"taps": {}, "kernel_aux": {}}
            if sync_cuda and use_cuda:
                torch.cuda.synchronize()
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0

        # Fast path: entire program statically proven bitwise identical!
        if self.plan.is_full_prefix_identical:
            outs = list(y_out) if isinstance(y_out, tuple) else [y_out]
            zeros = [torch.zeros_like(o, dtype=torch.float64) for o in outs]
            eps = self.config.epsilon
            status = "verified" if (eps is not None and 0.0 <= eps) else "bounded"
            return RuntimeCertificationResult(
                output=y_out,
                certified_bound=0.0,
                per_output_bounds=zeros,
                status=status,
                mode=mode,
                exec_ms=exec_ms,
                cert_ms=0.0,
                total_ms=exec_ms,
                n_identical_skipped=len(self.plan.identical_units),
                n_divergent_certified=0,
                n_aux_kernels_used=0,
                assumptions=sorted(self._template.assumptions),
            )

        if mode == "fast" and self._fast_chain is not None:
            t_c0 = time.perf_counter()
            fast_res = self._run_fast_chain(aux, y_out)
            cert_ms_sync = (time.perf_counter() - t_c0) * 1000.0
            if fast_res is not None:
                max_d, per_out, _, n_skip, n_div, n_aux = fast_res
                cert_ms = cert_ms_sync
                eps = self.config.epsilon
                if eps is not None:
                    status = "verified" if max_d <= eps else "inconclusive"
                    detail = "" if max_d <= eps else f"runtime bound {max_d:.4e} > epsilon {eps:g}"
                else:
                    status = "bounded"
                    detail = ""
                return RuntimeCertificationResult(
                    output=y_out,
                    certified_bound=max_d,
                    per_output_bounds=per_out,
                    status=status,
                    mode=mode,
                    exec_ms=exec_ms,
                    cert_ms=cert_ms,
                    total_ms=exec_ms + cert_ms,
                    n_identical_skipped=n_skip,
                    n_divergent_certified=n_div,
                    n_aux_kernels_used=n_aux,
                    assumptions=sorted(self._template.assumptions),
                    detail=detail,
                )

        if mode == "fast" and self._norm_cert is not None:
            norm_res = self._norm_cert.certify_fast(inputs, y_out, return_per_logit=return_per_logit)
            if norm_res is not None:
                max_d, per_out, cert_ms = norm_res
                eps = self.config.epsilon
                if eps is not None:
                    status = "verified" if max_d <= eps else "inconclusive"
                    detail = "" if max_d <= eps else f"runtime bound {max_d:.4e} > epsilon {eps:g}"
                else:
                    status = "bounded"
                    detail = ""
                return RuntimeCertificationResult(
                    output=y_out,
                    certified_bound=max_d,
                    per_output_bounds=per_out,
                    status=status,
                    mode=mode,
                    exec_ms=exec_ms,
                    cert_ms=cert_ms,
                    total_ms=exec_ms + cert_ms,
                    n_identical_skipped=len(self.plan.identical_units),
                    n_divergent_certified=len(self.plan.divergent_units),
                    n_aux_kernels_used=0,
                    assumptions=sorted(
                        set(self._template.assumptions)
                        | {"compiled scalar norm-envelope online certifier (monotone O(1) LUT + exact operator norms)"}
                    ),
                    detail=detail,
                )

        runner = _RuntimeBacksubRunner(self._template, self.plan, mode=mode)
        if sync_cuda and use_cuda:
            torch.cuda.synchronize()
        max_d, per_out, cert_ms, n_skip, n_div, n_aux = runner.certify_online(inputs, aux, y_out)
        if sync_cuda and use_cuda:
            torch.cuda.synchronize()

        eps = self.config.epsilon
        if eps is not None:
            status = "verified" if max_d <= eps else "inconclusive"
            detail = "" if max_d <= eps else f"runtime bound {max_d:.4e} > epsilon {eps:g}"
        else:
            status = "bounded"
            detail = ""

        return RuntimeCertificationResult(
            output=y_out,
            certified_bound=max_d,
            per_output_bounds=per_out,
            status=status,
            mode=mode,
            exec_ms=exec_ms,
            cert_ms=cert_ms,
            total_ms=exec_ms + cert_ms,
            n_identical_skipped=n_skip,
            n_divergent_certified=n_div,
            n_aux_kernels_used=n_aux,
            unit_reports=runner.reports,
            assumptions=sorted(runner.assumptions),
            detail=detail,
        )
