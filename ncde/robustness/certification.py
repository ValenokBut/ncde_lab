"""Interval propagation through RK4 and the conditional continuous-time bound."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ncde.paths import phi as c2_phi


def readout_margin_lipschitz(model, anchor: int):
    # Readout = LayerNorm -> Linear -> SiLU -> Linear.
    # LayerNorm global 2-norm Lipschitz <= ||gamma||_inf/sqrt(eps) in real arithmetic.
    ln = model.readout[0]
    fc = model.readout[1]
    last = model.readout[3]
    with torch.no_grad():
        intermediate = (
            1.1
            * torch.linalg.matrix_norm(fc.weight, ord=2).item()
            * ln.weight.detach().abs().max().item()
            / math.sqrt(ln.eps)
        )
        return [
            0.0
            if j == anchor
            else intermediate
            * torch.linalg.vector_norm(last.weight[anchor] - last.weight[j]).item()
            for j in range(last.weight.shape[0])
        ]


def field_global_bound(model):
    # Global tanh bound |tanh|<=1, |tanh'|<=1; operator norms are global.
    field = model.field
    gain = float(field.gain)
    with torch.no_grad():
        w = field.fc2.weight.detach()
        b = field.fc2.bias.detach()
        M = gain * torch.linalg.vector_norm(w.abs().sum(dim=1) + b.abs()).item()
        K = (
            gain
            * torch.linalg.matrix_norm(w, ord=2).item()
            * torch.linalg.matrix_norm(field.fc1.weight, ord=2).item()
        )
    return M, K


def reference_variation_bound(sample):
    # exact polynomial derivative triangle upper bound per cubic interval
    spline = sample["cs"]
    h = np.diff(sample["t"])
    if spline is None:
        return float(np.linalg.norm(np.diff(sample["knots"], axis=0), axis=-1).sum())
    c = spline.c  # [4,gap,channel] cubic coeff wrt local u=t-t_i
    dmax = (
        np.linalg.norm(c[2], axis=1)
        + 2 * h * np.linalg.norm(c[1], axis=1)
        + 3 * h * h * np.linalg.norm(c[0], axis=1)
    )
    return float(np.sum(h * dmax))


def continuum_analytic_cert(model, logits_np, sample, nu):
    """Sufficient margin radius for EXACT CDE, conditional on validated exact baseline margin.
    For ALL C1 perturbations D with D(0)=0, D(T)=0, ||D||inf<=eps,
    ||D'||inf<=nu, the difference satisfies in real arithmetic
    ||Z_T(Xref+D)-Z_T(Xref)|| <= M*(1+K*(Vref+nu))*exp(K*Vref)*eps.
    Uses global tanh bounds. No solver error certificate for baseline logits here.
    """
    y = int(np.argmax(logits_np))
    refTV = reference_variation_bound(sample)
    M, K = field_global_bound(model)
    if M <= 0:
        return float("inf"), refTV
    logC = math.log(M) + math.log1p(K * (refTV + nu)) + K * refTV
    LM = readout_margin_lipschitz(model, y)
    vals = []
    for j, lip in enumerate(LM):
        if j == y:
            continue
        margin = float(logits_np[y] - logits_np[j])
        if margin <= 0:
            vals.append(float("-inf"))
        elif lip > 0:
            vals.append(math.log(margin) - math.log(lip) - logC)
        else:
            vals.append(float("inf"))
    return float(math.exp(max(-745.0, min(600.0, min(vals))))) if min(vals) < math.log(
        1e200
    ) else float("inf"), refTV


def ia_affine(lo, hi, weight, bias):
    p = torch.clamp(weight, min=0)
    n = torch.clamp(weight, max=0)
    return lo @ p.T + hi @ n.T + bias, hi @ p.T + lo @ n.T + bias


def ia_mul(lo, hi, l2, h2):
    vv = torch.stack((lo * l2, lo * h2, hi * l2, hi * h2), dim=0)
    return vv.amin(0), vv.amax(0)


def ia_field(model, zlo, zhi):
    f = model.field
    a, b = ia_affine(zlo, zhi, f.fc1.weight, f.fc1.bias)
    a = a.tanh()
    b = b.tanh()
    lo, hi = ia_affine(a, b, f.fc2.weight, f.fc2.bias)
    return lo.reshape(-1, model.hidden, 3) * f.gain, hi.reshape(-1, model.hidden, 3) * f.gain


def ia_rhs(model, zlo, zhi, inc_lo, inc_hi):
    a, b = ia_field(model, zlo, zhi)
    lo, hi = ia_mul(a, b, inc_lo[:, None, :], inc_hi[:, None, :])
    return lo.sum(-1), hi.sum(-1)


def ia_rk4(model, zlo, zhi, ilo, ihi):
    k1l, k1h = ia_rhs(model, zlo, zhi, ilo, ihi)
    k2l, k2h = ia_rhs(model, zlo + 0.5 * k1l, zhi + 0.5 * k1h, ilo, ihi)
    k3l, k3h = ia_rhs(model, zlo + 0.5 * k2l, zhi + 0.5 * k2h, ilo, ihi)
    k4l, k4h = ia_rhs(model, zlo + k3l, zhi + k3h, ilo, ihi)
    return zlo + (k1l + 2 * k2l + 2 * k3l + k4l) / 6, zhi + (k1h + 2 * k2h + 2 * k3h + k4h) / 6


def ia_readout(model, zlo, zhi, xstart, xend):
    ln, fc, last = model.readout[0], model.readout[1], model.readout[3]
    meanlo = zlo.mean(-1, keepdim=True)
    meanhi = zhi.mean(-1, keepdim=True)
    dlo = zlo - meanhi
    dhi = zhi - meanlo
    nearest = torch.where(dlo > 0, dlo, torch.where(dhi < 0, dhi, torch.zeros_like(dlo)))
    vmin = nearest.square().mean(-1, keepdim=True)
    vmax = torch.maximum(dlo.square(), dhi.square()).mean(-1, keepdim=True)
    ilo = 1 / torch.sqrt(vmax + ln.eps)
    ihi = 1 / torch.sqrt(vmin + ln.eps)
    nlo, nhi = ia_mul(dlo, dhi, ilo, ihi)
    gamma = ln.weight
    shift = ln.bias
    nlo, nhi = ia_mul(nlo, nhi, gamma, gamma)
    nlo += shift
    nhi += shift
    a, b = ia_affine(nlo, nhi, fc.weight, fc.bias)
    sl = a * torch.sigmoid(a)
    sh = b * torch.sigmoid(b)
    critical = -1.2784645428
    crosses = (a <= critical) & (b >= critical)
    lowest = torch.minimum(sl, sh)
    lowest = torch.where(
        crosses, torch.minimum(lowest, torch.full_like(lowest, -0.2784645428)), lowest
    )
    highest = torch.maximum(sl, sh)
    lo, hi = ia_affine(lowest, highest, last.weight, last.bias)
    constant = model.endpoint_head(torch.cat((xstart, xend), dim=-1))
    return lo + constant, hi + constant


def interval_cert_batched(
    model, ref, caps, q, expected_y, eps, numerical_pad=1e-6, return_bounds=False
):
    """IBP over all FULL-PATH bump coefficients ||alpha_i||2<=cap_i.
    Exact enclosure for the fixed 2-substeps-per-control-increment RK4 computational graph
    in REAL arithmetic. Explicitly abstains unless ALL allowed paths use same 2 substeps.
    Numeric calculations use conventional floats, not outward-directed rounding.
    """
    with torch.no_grad():
        B, T, D = ref.shape
        g = caps.shape[1]
        if T != g * q + 1:
            raise ValueError("bad RK4 discretization")
        delta = ref[:, 1:, :] - ref[:, :-1, :]
        u = torch.arange(q, device=ref.device, dtype=ref.dtype) / q
        qdiff = torch.diff(
            torch.cat((c2_phi(u), torch.ones(1, device=ref.device, dtype=ref.dtype) * 0))
        )
        # The final difference goes to zero at knot.
        width = (caps[:, :, None] * qdiff.abs()[None, None, :]).reshape(B, g * q)
        # Euclidean bound ||dxref + delta_bump|| <= ||dxref|| + ||alpha||*|dphi|
        maxnorm = delta.norm(dim=-1) + width
        orig_norm = delta.norm(dim=-1)
        nsteps = torch.clamp(
            torch.ceil(orig_norm / model.max_dx).to(torch.int64), min=model.min_substeps
        )
        minnorm = torch.clamp(orig_norm - width, min=0.0)
        # For all admissible alpha, the adaptive integrator uses exactly reference nsteps.
        upper_condition = maxnorm <= nsteps * model.max_dx - 1e-7
        lower_condition = (nsteps <= model.min_substeps) | (
            minnorm > (nsteps - 1) * model.max_dx + 1e-7
        )
        fixed = (upper_condition & lower_condition).all(dim=1)
        z = model.initial(ref[:, 0, :])
        zlo = z.clone()
        zhi = z.clone()
        if B != 1:
            raise ValueError(
                "Certificate audit is per-sample: model.integrate nsteps is batch-dependent"
            )
        for t in range(T - 1):
            nstep = int(nsteps[0, t].item())
            ilo = (delta[:, t, :] - width[:, t, None]) / nstep
            ihi = (delta[:, t, :] + width[:, t, None]) / nstep
            for _ in range(nstep):
                zlo, zhi = ia_rk4(model, zlo, zhi, ilo, ihi)
            if not bool(torch.isfinite(zlo).all() and torch.isfinite(zhi).all()):
                num_classes = model.readout[-1].out_features
                empty = (
                    torch.full((B, num_classes), float("-inf"), device=ref.device),
                    torch.full((B, num_classes), float("inf"), device=ref.device),
                )
                result = (
                    torch.zeros(B, device=ref.device, dtype=torch.bool),
                    fixed,
                    torch.full((B,), float("inf"), device=ref.device),
                )
                return (*result, *empty) if return_bounds else result
        llo, lhi = ia_readout(model, zlo, zhi, ref[:, 0, :], ref[:, -1, :])
        idx = torch.arange(B, device=ref.device)
        safe = (
            llo[idx, expected_y]
            > torch.where(
                F.one_hot(expected_y, llo.shape[1]).bool(), torch.full_like(lhi, float("-inf")), lhi
            )
            .max(1)
            .values
            + numerical_pad
        )
        width_logits = (lhi - llo).max(dim=-1).values
        result = (safe & fixed, fixed, width_logits)
        return (*result, llo, lhi) if return_bounds else result
