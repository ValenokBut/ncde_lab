"""Scores computed entirely from the revealed knots. Class pairs are protocol-specific."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from ncde.bounds.support import InfeasibleSkeleton, inherited_limits

POLICIES = (
    "joint_fixed",
    "joint_current",
    "joint_multiclass",
    "box_fixed",
    "max_area",
    "max_sensitivity",
    "joint_fixed_global",
    "joint_current_global",
    "joint_multiclass_global",
    "lie4_c",
    "hermite_area_c",
    "hermite_direct",
    "geometry",
    "longest",
    "random",
    "uniform",
    "gp_variance",
)
DIDO_POLICIES = (
    "joint_fixed",
    "joint_current",
    "joint_multiclass",
    "box_fixed",
    "max_area",
    "max_sensitivity",
    "joint_fixed_global",
    "joint_current_global",
    "joint_multiclass_global",
)
PAIRS = ((0, 1), (0, 2), (1, 2))


PILOT = (
    "lie4_c",
    "hermite_area_c",
    "hermite_direct",
    "dido_joint_local",
    "dido_joint_local_fixed",
    "dido_joint_global",
    "dido_box_local",
    "dido_area_local",
    "geometry",
    "c_norm",
    "bump_H",
    "longest",
    "random",
)
PILOT_DIDO = (
    "dido_joint_local",
    "dido_joint_local_fixed",
    "dido_joint_global",
    "dido_box_local",
    "dido_area_local",
)
SEQUENTIAL = (
    "lie4_c",
    "hermite_area_c",
    "hermite_direct",
    "geometry",
    "c_norm",
    "old_H",
    "longest",
    "random",
)

PROTOCOLS = {"frozen": POLICIES, "dido": PILOT, "sequential": SEQUENTIAL}


@dataclass
class DidoContext:
    dido: object
    initial_t: np.ndarray
    initial_L: np.ndarray
    global_L: float


def old_dido_scores(
    x_observed: np.ndarray,
    t_observed: np.ndarray,
    c_np: np.ndarray,
    ctx: DidoContext,
    c_fixed_np: np.ndarray | None = None,
):
    """Joint support with per-gap speed limits inherited from the initial grid."""
    from ncde.bounds.speed import inherited_feasibility
    from ncde.bounds.support import box_support, joint_support

    h = np.diff(t_observed)
    ok, L, displ, ell = inherited_feasibility(ctx.initial_t, ctx.initial_L, t_observed, x_observed)
    ok_global, _, _, ell_global = inherited_feasibility(
        ctx.initial_t, np.array([ctx.global_L, ctx.global_L]), t_observed, x_observed
    )
    out = dict(
        local_feasible=bool(ok.all()),
        global_feasible=bool(ok_global.all()),
        local_violating_gaps=int((~ok).sum()),
        global_violating_gaps=int((~ok_global).sum()),
        local_L=L,
        global_L=ctx.global_L,
    )
    d = torch.as_tensor(np.diff(x_observed, axis=0), dtype=torch.float64, device=ctx.dido.device)
    c = torch.as_tensor(c_np, dtype=torch.float64, device=ctx.dido.device)
    local_ell = torch.as_tensor(ell, dtype=torch.float64, device=ctx.dido.device)
    global_ell = torch.as_tensor(ell_global, dtype=torch.float64, device=ctx.dido.device)

    def make(kind: str, applicable: bool, allowed: torch.Tensor):
        if not applicable:
            return h.copy()  # Longest-gap fallback
        if kind == "joint":
            result = joint_support(ctx.dido, d, allowed, c)
        elif kind == "box":
            result = box_support(ctx.dido, d, allowed, c)
        elif kind == "area":
            result = ctx.dido.area(torch.linalg.vector_norm(d, dim=-1), allowed)
        else:
            raise ValueError(kind)
        return result.detach().cpu().numpy().astype(np.float64)

    scores = {
        "dido_joint_local": make("joint", out["local_feasible"], local_ell),
        "dido_joint_global": make("joint", out["global_feasible"], global_ell),
        "dido_box_local": make("box", out["local_feasible"], local_ell),
        "dido_area_local": make("area", out["local_feasible"], local_ell),
    }
    if c_fixed_np is not None:
        cf = torch.as_tensor(c_fixed_np, dtype=torch.float64, device=ctx.dido.device)
        scores["dido_joint_local_fixed"] = (
            joint_support(ctx.dido, d, local_ell, cf).detach().cpu().numpy()
            if out["local_feasible"]
            else h.copy()
        )
    return scores, out


def wedge(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Last axis d=3, return [01,02,12]."""
    return np.stack(
        (
            u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
            u[..., 0] * v[..., 2] - u[..., 2] * v[..., 0],
            u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
        ),
        axis=-1,
    )


def lie4_area(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Quadratic-exact signed chord areas, including 3-point fallback.

    Internal gaps average two adjacent triple-curvature estimates. With only
    three observations there are only two gaps: use the one available triple
    for EACH. Boundary gaps always use one-sided three-point curvature.
    Applies to all three 2D coordinate planes in a 3-channel input.
    """
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    if len(x) != len(t) or x.ndim != 2 or x.shape[-1] != 3 or len(t) < 3:
        raise ValueError("At least 3 knots of dimension 3 required")
    h = np.diff(t)
    v = np.diff(x, axis=0) / h[:, None]
    if np.any(h <= 0):
        raise ValueError("Observed times must be increasing")
    g = len(h)
    res = np.empty((g, 3), float)
    for i in range(g):
        prev = None
        nxt = None
        if i > 0:
            prev = (h[i] ** 3 / 6.0) * wedge(v[i - 1], v[i]) / (h[i - 1] + h[i])
        if i + 1 < g:
            nxt = (h[i] ** 3 / 6.0) * wedge(v[i], v[i + 1]) / (h[i] + h[i + 1])
        res[i] = (
            (prev + nxt) / 2
            if prev is not None and nxt is not None
            else (prev if nxt is None else nxt)
        )
    return res


def make_hermite(t: np.ndarray, x: np.ndarray) -> CubicHermiteSpline:
    """Visible-knot only, noncyclic cubic Hermite with finite-difference slopes.

    np.gradient(edge_order=2) is quadratic-exact for initial 3 knots and is
    valid for irregular knots. This is a fixed baseline, no dataset tuning.
    """
    if len(t) < 3:
        raise ValueError("Hermite requires at least 3 nodes in this experiment")
    tangents = np.gradient(x, t, axis=0, edge_order=2)
    return CubicHermiteSpline(t, x, tangents, axis=0)


def hermite_area(t: np.ndarray, x: np.ndarray, herm: CubicHermiteSpline) -> np.ndarray:
    """True Hermite-chord signed area, via 8-node Gauss quadrature (poly exact)."""
    h = np.diff(t)
    g = len(h)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    u = (nodes + 1) / 2
    weights = weights / 2
    query = (t[:-1, None] + h[:, None] * u[None, :]).reshape(-1)
    yy = herm(query).reshape(g, len(u), x.shape[1])
    dy = herm(query, 1).reshape(g, len(u), x.shape[1])
    xx = yy - x[:-1, None, :]
    area_integrand = wedge(xx, dy)  # shape g,u,3
    return 0.5 * h[:, None] * np.einsum("j,gjp->gp", weights, area_integrand)


def grid_for_gap(t: np.ndarray, q: int) -> np.ndarray:
    u = np.arange(q, dtype=float) / q
    return np.concatenate([(t[:-1, None] + np.diff(t)[:, None] * u[None, :]).reshape(-1), t[-1:]])


def make_linear_reference(t: np.ndarray, x: np.ndarray, q: int) -> np.ndarray:
    u = np.arange(q, dtype=float) / q
    y = x[:-1, None, :] + u[None, :, None] * np.diff(x, axis=0)[:, None, :]
    result = np.concatenate((y.reshape(-1, x.shape[1]), x[-1:]), axis=0).astype(np.float32)
    return result


def make_hermite_hybrid_batch(
    t: np.ndarray, x: np.ndarray, q: int, base: np.ndarray, herm: CubicHermiteSpline
) -> np.ndarray:
    """Batch of paths: Hermite only in the candidate gap, linear elsewhere."""
    g = len(t) - 1
    queries = grid_for_gap(t, q)
    y_h = herm(queries).astype(np.float32)
    # Using actual observed values at knots avoids float drifts.
    y_h[::q] = x.astype(np.float32)
    out = np.broadcast_to(base[None, :, :], (g, *base.shape)).copy()
    for i in range(g):
        out[i, i * q : (i + 1) * q + 1, :] = y_h[i * q : (i + 1) * q + 1, :]
    return out


def native_interpolate(t: np.ndarray, x: np.ndarray, kind: str, grid: int) -> np.ndarray:
    q = np.linspace(0, 1, grid, dtype=float)
    if kind == "linear":
        yy = np.stack([np.interp(q, t, x[:, j]) for j in range(x.shape[1])], axis=-1)
    elif kind == "cubic":
        yy = CubicSpline(t, x, axis=0, bc_type="natural")(q)
    else:
        raise ValueError(kind)
    return yy.astype(np.float32)


def softmax_nll(logits: np.ndarray, y: int) -> float:
    logits = np.asarray(logits, dtype=float)
    shift = logits - logits.max()
    return float(np.log(np.exp(shift).sum()) - shift[y])


def vdc(k: int) -> float:
    out = 0.0
    scale = 0.5
    while k:
        out += scale * (k & 1)
        k >>= 1
        scale *= 0.5
    return out


def gp_variance(indices: np.ndarray, n_dense: int, lengthscale: float = 0.14, jitter: float = 0.02):
    """GP variance at candidate midpoints."""
    t = np.asarray(indices, dtype=float) / (n_dense - 1)
    mids = (np.asarray(indices[:-1]) + np.asarray(indices[1:])) // 2
    query = mids / (n_dense - 1)
    ker = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None, :]) / lengthscale) ** 2)
    K = ker(t, t) + jitter * np.eye(len(t))
    C = ker(t, query)
    return np.maximum(0.0, 1.0 - np.sum(C * np.linalg.solve(K, C), axis=0))


def score_policies(
    model,
    x_observed,
    t_observed,
    indices,
    microsteps,
    device,
    native_logits,
    dido_context=None,
    fixed_pair=None,
    legacy_cert=None,
    n_dense=None,
):
    """Dido from Certificate3D.core; Lie4 and Hermite from the same coefficients.

    Core uses observed knots only (not per-gap microsteps), adjoint at END of gap,
    bracket at START. This is intentionally distinct from the later score_from_target.
    """
    from ncde.bounds.support import Skeleton, box_support, joint_support

    if legacy_cert is None or dido_context is None or n_dense is None:
        raise ValueError("Old Certificate3D core / Dido calibration required")
    h = np.diff(t_observed)
    g = len(h)
    ob = torch.tensor(x_observed, device=device, dtype=torch.float32, requires_grad=True)
    sk = Skeleton(torch.tensor(indices, device=device, dtype=torch.long), ob, int(n_dense))
    core = legacy_cert.core(sk)
    c_all = core.coeff.detach()
    a, b = map(int, core.logits.topk(2).indices.tolist())
    if fixed_pair is None:
        fixed_pair = (a, b)
    fa, fb = map(int, fixed_pair)
    c_current = c_all[:, a] - c_all[:, b]
    c_fixed = c_all[:, fa] - c_all[:, fb]
    """Joint support with per-gap speed limits inherited from the initial grid."""
    from ncde.bounds.speed import inherited_feasibility

    ok, L, chord, ell = inherited_feasibility(
        dido_context.initial_t, dido_context.initial_L, t_observed, x_observed
    )
    ok_global, _, _, ell_global = inherited_feasibility(
        dido_context.initial_t,
        np.array([dido_context.global_L, dido_context.global_L]),
        t_observed,
        x_observed,
    )
    feasible_local = bool(np.all(ok))
    feasible_global = bool(np.all(ok_global))
    d = core.increments
    e = torch.tensor(ell, device=device, dtype=torch.float64)
    eg = torch.tensor(ell_global, device=device, dtype=torch.float64)
    torch.tensor(h, device=device, dtype=d.dtype)
    if feasible_local:
        local_fixed = joint_support(legacy_cert.dido, d, e, c_fixed)
        local_current = joint_support(legacy_cert.dido, d, e, c_current)
        box = box_support(legacy_cert.dido, d, e, c_fixed)
        ar = legacy_cert.dido.area(torch.linalg.vector_norm(d.to(torch.float64), dim=-1), e)
        sen = torch.linalg.vector_norm(c_fixed, dim=-1)
        local_mc, details = legacy_cert.multiclass_score(
            sk, torch.as_tensor(L, device=device, dtype=d.dtype), gamma=0.5, tau=1.0
        )
    if feasible_global:
        global_fixed = joint_support(legacy_cert.dido, d, eg, c_fixed)
        global_current = joint_support(legacy_cert.dido, d, eg, c_current)
        global_mc, _ = legacy_cert.multiclass_score(
            sk, torch.full((g,), dido_context.global_L, device=device), gamma=0.5, tau=1.0
        )

    def npval(t):
        return t.detach().cpu().numpy().astype(float)

    scores = {
        "joint_fixed": npval(local_fixed) if feasible_local else h.copy(),
        "joint_current": npval(local_current) if feasible_local else h.copy(),
        "joint_multiclass": npval(local_mc) if feasible_local else h.copy(),
        "box_fixed": npval(box) if feasible_local else h.copy(),
        "max_area": npval(ar) if feasible_local else h.copy(),
        "max_sensitivity": npval(sen) if feasible_local else h.copy(),
        "joint_fixed_global": npval(global_fixed) if feasible_global else h.copy(),
        "joint_current_global": npval(global_current) if feasible_global else h.copy(),
        "joint_multiclass_global": npval(global_mc) if feasible_global else h.copy(),
    }
    ref_np = make_linear_reference(t_observed, x_observed, microsteps)
    herm = make_hermite(t_observed, x_observed)
    area_lie = lie4_area(x_observed, t_observed)
    area_herm = hermite_area(t_observed, x_observed, herm)
    c_np = npval(c_current)
    lin = torch.as_tensor(ref_np[None, :, :], dtype=torch.float32, device=device)
    hybrid_np = make_hermite_hybrid_batch(t_observed, x_observed, microsteps, ref_np, herm)
    with torch.no_grad():
        lin_logit = model.integrate(lin).detach().cpu().numpy()[0]
        hybrid = (
            model.integrate(torch.as_tensor(hybrid_np, device=device, dtype=torch.float32))
            .detach()
            .cpu()
            .numpy()
        )
    lm = float(lin_logit[a] - lin_logit[b])
    hm = hybrid[:, a] - hybrid[:, b]
    scores.update(
        {
            "lie4_c": np.abs(np.einsum("gp,gp->g", area_lie, c_np)),
            "hermite_area_c": np.abs(np.einsum("gp,gp->g", area_herm, c_np)),
            "hermite_direct": np.abs(hm - lm),
            "geometry": np.linalg.norm(area_lie, axis=1),
            "longest": h.copy(),
            "random": np.zeros(g),
            "uniform": h.copy(),
            "gp_variance": gp_variance(indices, int(n_dense)),
        }
    )
    info = dict(
        local_feasible=feasible_local,
        global_feasible=feasible_global,
        local_violating_gaps=int((~ok).sum()),
        global_violating_gaps=int((~ok_global).sum()),
    )
    return scores, dict(
        c=c_np,
        lie_areas=area_lie,
        hermite_areas=area_herm,
        hermite_direct=hm - lm,
        classes=(a, b),
        linear_margin=lm,
        dido_info=info,
    )


def select_gap(
    policy: str, scores: dict, indices: np.ndarray, rng: np.random.Generator, step: int = 0
) -> int:
    possible = np.flatnonzero(np.diff(indices) > 1)
    if len(possible) == 0:
        return -1
    if policy == "random":
        return int(rng.choice(possible))
    if policy == "uniform":
        target = vdc(step + 1)
        mids = (indices[:-1] + indices[1:]) // 2
        return int(possible[np.argmin(np.abs(mids[possible] / (indices[-1]) - target))])
    sc = np.asarray(scores[policy], dtype=float)
    sc = np.nan_to_num(sc, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    return int(possible[int(np.argmax(sc[possible]))])


def pilot_scores(
    model,
    x_observed: np.ndarray,
    t_observed: np.ndarray,
    indices: np.ndarray,
    microsteps: int,
    device: torch.device,
    native_logits: np.ndarray,
    dido_context: DidoContext | None = None,
    fixed_pair: tuple[int, int] | None = None,
):
    """Scores only from observed values; test labels and dense future unavailable."""
    from ncde.brackets import score_from_target

    h = np.diff(t_observed)
    g = len(h)
    ref_np = make_linear_reference(t_observed, x_observed, microsteps)
    herm = make_hermite(t_observed, x_observed)
    area_lie = lie4_area(x_observed, t_observed)
    area_herm = hermite_area(t_observed, x_observed, herm)

    lin = torch.as_tensor(ref_np[None, :, :], dtype=torch.float32, device=device).requires_grad_(
        True
    )
    # Classes selected by the CURRENT deployed interpolation, not the held-out truth.
    pair = np.argsort(-native_logits)[:2]
    a, b = int(pair[0]), int(pair[1])
    with torch.enable_grad():
        states, logits = model.integrate(lin, return_states=True)
        target = logits[:, a] - logits[:, b]
        wdx = torch.as_tensor(
            np.diff(x_observed, axis=0)[None, :, :], dtype=torch.float32, device=device
        )
        amps = torch.ones((1, g), dtype=torch.float32, device=device)
        c, w, _ = score_from_target(
            model, states, target, microsteps, wdx, amps, create_graph=False
        )
        c_np = c.detach().cpu().numpy()[0]
        if fixed_pair is None or tuple(fixed_pair) == (a, b):
            c_fixed_np = c_np
        else:
            fa, fb = map(int, fixed_pair)
            target_fixed = logits[:, fa] - logits[:, fb]
            c_fixed, _, _ = score_from_target(
                model, states, target_fixed, microsteps, wdx, amps, create_graph=False
            )
            c_fixed_np = c_fixed.detach().cpu().numpy()[0]
        lin_logits = logits.detach().cpu().numpy()[0]
    hybrid_np = make_hermite_hybrid_batch(t_observed, x_observed, microsteps, ref_np, herm)
    with torch.no_grad():
        hl = (
            model.integrate(torch.as_tensor(hybrid_np, device=device, dtype=torch.float32))
            .detach()
            .cpu()
            .numpy()
        )
    lin_margin = float(lin_logits[a] - lin_logits[b])
    h_margin = hl[:, a] - hl[:, b]

    # Legacy clean-hotspots C2 bump family, NOT the original Dido certificate.
    from ncde.paths import bump_amplitude

    amp = bump_amplitude(h)
    old_h = (16 / 35) * amp * np.linalg.norm(w.detach().cpu().numpy()[0], axis=1)
    scores = {
        "lie4_c": np.abs(np.einsum("gp,gp->g", area_lie, c_np)),
        "hermite_area_c": np.abs(np.einsum("gp,gp->g", area_herm, c_np)),
        "hermite_direct": np.abs(h_margin - lin_margin),
        "geometry": np.linalg.norm(area_lie, axis=1),
        "c_norm": np.linalg.norm(c_np, axis=1),
        "bump_H": old_h,
        "longest": h.copy(),
        "random": np.zeros(g),
    }
    dido_info = None
    if dido_context is None:
        scores["old_H"] = scores.pop("bump_H")
    else:
        dido_scores, dido_info = old_dido_scores(
            x_observed, t_observed, c_np, dido_context, c_fixed_np
        )
        scores.update(dido_scores)
    return scores, dict(
        c=c_np,
        lie_areas=area_lie,
        hermite_areas=area_herm,
        hermite_direct=h_margin - lin_margin,
        classes=(a, b),
        linear_margin=lin_margin,
        dido_info=dido_info,
    )


FIRST_POLICIES = (
    "joint_fixed",
    "box_fixed",
    "joint_current",
    "joint_multiclass",
    "max_area",
    "max_sensitivity",
    "longest",
    "uniform",
    "gp_variance",
    "random",
)


def pair_logits(core):
    return tuple(int(k) for k in core.logits.topk(2).indices.tolist())


def available(sk):
    idx = sk.t_idx
    valid = (idx[1:] - idx[:-1]) >= 2
    gaps = torch.arange(len(idx) - 1, device=idx.device)[valid]
    mids = ((idx[:-1] + idx[1:]) // 2)[valid]
    return gaps, mids


def first_gp_variance(sk, mids, lengthscale=0.14, jitter=0.02):
    t = sk.time.to(torch.float64)
    v = mids.to(torch.float64) / (sk.n_dense - 1)
    ker = lambda a, b: torch.exp(-0.5 * ((a[:, None] - b[None, :]) / lengthscale).square())
    K = ker(t, t) + jitter * torch.eye(len(t), device=t.device, dtype=t.dtype)
    C = ker(t, v)
    return (1.0 - (C * torch.linalg.solve(K, C)).sum(0)).clamp_min(0)


def first_query(
    policy,
    sk,
    initial_sk,
    initial_L,
    initial_pair,
    cert,
    rng,
    step,
    gamma=0.5,
    tau=1.0,
    gp_lengthscale=0.14,
):
    gaps, mids = available(sk)
    if len(gaps) == 0:
        return None, {"fallback": 0, "no_candidates": 1}
    if policy == "random":
        selected = int(rng.integers(len(gaps)))
        return int(mids[selected]), {"fallback": 0}
    if policy == "uniform":
        pos = vdc(step + 1)
        selected = int(torch.argmin((mids.to(torch.float64) / (sk.n_dense - 1) - pos).abs()))
        return int(mids[selected]), {"fallback": 0}
    if policy == "longest":
        length = sk.t_idx[gaps + 1] - sk.t_idx[gaps]
        return int(mids[int(length.argmax())]), {"fallback": 0}
    if policy == "gp_variance":
        scores = first_gp_variance(sk, mids, gp_lengthscale)
        return int(mids[int(scores.argmax())]), {"fallback": 0}
    limits = inherited_limits(initial_sk.t_idx, initial_L, sk.t_idx)
    try:
        core = cert.core(sk)
        if policy == "joint_multiclass":
            scores, _ = cert.multiclass_score(sk, limits, gamma=gamma, tau=tau)
        else:
            pair = initial_pair if policy != "joint_current" else pair_logits(core)
            _, local = cert.local(sk, limits, pair)
            scores = {
                "joint_fixed": local["joint"],
                "box_fixed": local["box"],
                "joint_current": local["joint"],
                "max_area": local["area"],
                "max_sensitivity": local["sensitivity"],
            }[policy]
        scores = scores[gaps]
        return int(mids[int(scores.argmax())]), {"fallback": 0}
    except InfeasibleSkeleton:
        # The same fallback applies to all policies requiring a feasible speed bound.
        length = sk.t_idx[gaps + 1] - sk.t_idx[gaps]
        return int(mids[int(length.argmax())]), {"fallback": 1, "cause": "infeasible_L"}
