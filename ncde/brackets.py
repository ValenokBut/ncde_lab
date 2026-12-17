"""Exact analytic MLP Lie brackets and discrete-adjoint gradients.

The target-specific score measures hidden *oriented-area* sensitivity,
not generic input gradients. It is evaluated at the interpolation reference.
"""

from __future__ import annotations

import torch


def pair_indices(d):
    return [(j, k) for j in range(d) for k in range(j + 1, d)]


def brackets_batch(field, z):
    """[B,G,H] -> [B,G,P,H], brackets [V_j,V_k]=DV_k V_j-DV_j V_k."""
    shape = z.shape[:-1]
    zz = z.reshape(-1, z.shape[-1])
    h = torch.tanh(field.fc1(zz))
    dh = 1 - h * h
    v = field(zz)  # [BG,H,d]
    jac_dir = torch.einsum("wh,bhd->bwd", field.fc1.weight, v)
    w = field.fc2.weight.view(field.hidden, field.channels, field.width)
    out = []
    for j, k in pair_indices(field.channels):
        z1 = torch.einsum("hw,bw->bh", w[:, k], dh * jac_dir[:, :, j])
        z2 = torch.einsum("hw,bw->bh", w[:, j], dh * jac_dir[:, :, k])
        out.append(field.gain * (z1 - z2))
    return torch.stack(out, dim=-2).reshape(*shape, len(out), field.hidden)


def logit_pair_target(logits, y, rank=0):
    """One rival class per case, chosen by current model prediction and true y."""
    other = logits.detach().clone()
    other.scatter_(1, y[:, None], -1e9)
    n = min(rank + 1, logits.shape[1] - 1)
    rivals = other.topk(n, dim=-1).indices[:, rank]
    return logits.gather(1, y[:, None]).squeeze(1) - logits.gather(1, rivals[:, None]).squeeze(
        1
    ), rivals


def predicted_pair_target(logits, rank=1):
    """Independent of test labels. For audit: predicted top versus runner-up."""
    inds = logits.detach().topk(max(rank + 1, 2), dim=-1).indices
    a = inds[:, 0]
    b = inds[:, rank]
    return logits.gather(1, a[:, None]).squeeze(1) - logits.gather(1, b[:, None]).squeeze(1), a, b


def reference_forward(model, base, keep_states):
    if keep_states:
        states, logits = model.integrate(base, return_states=True)
        return states, logits
    return None, model.integrate(base)


def score_from_target(model, states, target, microsteps, wdx, amp, create_graph=False):
    """Calculate adjoint x bracket for each gap and bounded bump direction.

    Returns c[B,G,P], w[B,G,d], R[B,G] (first-order coefficient budget).
    Each state/target batch is independent; derivative of summed scalar target
    equals per-example derivative. Inverse-time transport is via autograd.
    """
    n_gaps = wdx.shape[1]
    picks = [states[i * microsteps] for i in range(n_gaps)]
    grads = torch.autograd.grad(
        target.sum(), picks, retain_graph=True, create_graph=create_graph, allow_unused=False
    )
    adj = torch.stack(grads, dim=1)  # [B,G,H]
    zz = torch.stack(picks, dim=1)
    bracket = brackets_batch(model.field, zz)
    c = torch.einsum("bgh,bgph->bgp", adj, bracket)
    w = torch.zeros_like(wdx)
    for p, (j, k) in enumerate(pair_indices(wdx.shape[-1])):
        # coeff in  sum C_jk (dx_j n_k - dx_k n_j)
        w_j = -c[:, :, p] * wdx[:, :, k]
        w_k = c[:, :, p] * wdx[:, :, j]
        w = (
            w
            + torch.nn.functional.one_hot(torch.tensor(j, device=w.device), wdx.shape[-1]).to(w)
            * w_j[:, :, None]
        )
        w = (
            w
            + torch.nn.functional.one_hot(torch.tensor(k, device=w.device), wdx.shape[-1]).to(w)
            * w_k[:, :, None]
        )
    integral_phi = 16.0 / 35.0
    gain = integral_phi * amp * torch.linalg.vector_norm(w, dim=-1)
    return c, w, gain


def bracket_coefficients(
    model, states, logits, y, microsteps, wdx, amp, views=2, create_graph=False
):
    cs = []
    hs = []
    selected = []
    for rank in range(min(views, logits.shape[-1] - 1)):
        margin, rival = logit_pair_target(logits, y, rank=rank)
        c, w, h = score_from_target(
            model, states, margin, microsteps, wdx, amp, create_graph=create_graph
        )
        # Signed area variation induced by a positive bump is -Iphi*w·n.
        # Thus +w direction reduces margin.
        direction = w / (w.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        cs.append(amp[:, :, None] * direction.detach())
        hs.append(h.detach())
        selected.append(rival.detach())
    return torch.stack(cs), torch.stack(hs), torch.stack(selected)


def hutchinson_variance_reg(model, states, logits, microsteps, wdx, amp, seed=None):
    """Unbiased one-probe estimator for centered-logit variance under
    independent isotropic random C2 bumps of fixed radius `amp`.

    E_var logits sensitivity approx (Iphi^2/d) sum amp_i^2 ||W_i||_F^2.
    One Rademacher projection estimates Frobenius norm of centered logits.
    NB: differentiation of this loss requires CREATE_GRAPH and 2nd-order AD.
    """
    eps = torch.randint(0, 2, logits.shape, device=logits.device, dtype=torch.int64)
    eps = 2 * eps.to(logits.dtype) - 1
    eps = eps - eps.mean(dim=-1, keepdim=True)
    target = (eps * logits).sum(dim=-1)
    _, w, _ = score_from_target(model, states, target, microsteps, wdx, amp, create_graph=True)
    return (((16 / 35) ** 2 / wdx.shape[-1]) * amp.square() * w.square().sum(-1)).sum(-1).mean()
