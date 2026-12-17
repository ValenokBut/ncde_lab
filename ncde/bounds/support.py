"""Leading-order, target-specific DIDO support for 3D controlled differential equations.

The exact *level-two support* in d=3 with Euclidean speed <= L has a
closed-form reduction to planar Dido. This does NOT make the nonlinear CDE
identified-set diameter exact; T1/T2 still have a controlled-Taylor remainder.

Area convention A^{ab}=1/2 int (Xa-Xa0)dXb-(Xb-Xb0)dXa.
Coeff order: (c_01,c_02,c_12). Dual vector w=(c_12,-c_02,c_01).
For each gap with chord D and arclength allowance ell=L*h:
 support = |w| Dido( |D-(D.w_hat)w_hat|, sqrt(ell^2-(D.w_hat)^2) ).
This is the joint support of the three coupled hidden areas, not a box.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ncde.bounds.dido import DidoGeometry, InfeasibleSkeleton


@dataclass
class Skeleton:
    t_idx: torch.Tensor
    observations: torch.Tensor
    n_dense: int

    @property
    def time(self):
        return self.t_idx.to(self.observations.dtype) / (self.n_dense - 1)

    def with_observation(self, new_index: int, new_value: torch.Tensor):
        m = int(new_index)
        pos = int(torch.searchsorted(self.t_idx, self.t_idx.new_tensor(m)))
        if (
            pos > 0
            and int(self.t_idx[pos - 1]) == m
            or pos < len(self.t_idx)
            and int(self.t_idx[pos]) == m
        ):
            raise ValueError("Duplicate observation")
        return Skeleton(
            torch.cat([self.t_idx[:pos], self.t_idx.new_tensor([m]), self.t_idx[pos:]]),
            torch.cat([self.observations[:pos], new_value.reshape(1, -1), self.observations[pos:]]),
            self.n_dense,
        )


def inherited_limits(initial_idx: torch.Tensor, initial_L: torch.Tensor, current_idx: torch.Tensor):
    pos = (
        torch.searchsorted(initial_idx.contiguous(), current_idx[:-1].contiguous(), right=True) - 1
    )
    return initial_L[pos.clamp(0, len(initial_L) - 1)]


def joint_support(
    dido: DidoGeometry, displacement: torch.Tensor, ell: torch.Tensor, coeff: torch.Tensor
):
    """d=3 joint hidden-area support. Broadcast [...,3] inputs, [...]."""
    d = displacement.to(torch.float64)
    e = ell.to(torch.float64)
    c = coeff.to(torch.float64)
    if d.shape[-1] != 3 or c.shape[-1] != 3:
        raise ValueError("Only 3D input and 3 (01,02,12) coefficients supported")
    w = torch.stack([c[..., 2], -c[..., 1], c[..., 0]], dim=-1)
    cn = torch.linalg.vector_norm(w, dim=-1)
    unit = w / cn[..., None].clamp_min(1e-30)
    d_par = (d * unit).sum(-1)
    d_perp2 = (d * d).sum(-1) - d_par.square()
    rp = torch.sqrt(d_perp2.clamp_min(0))
    ep = torch.sqrt((e * e - d_par.square()).clamp_min(0))
    # Catch actual impossible speed assumption for the original 3D segment.
    bad = torch.linalg.vector_norm(d, dim=-1) > e * (1 + 1e-9) + 1e-10
    if bool(bad.any()):
        raise InfeasibleSkeleton("3D observed chord exceeds L_i h_i")
    area = dido.area(rp, ep)
    return (cn * area).to(displacement.dtype)


def box_support(
    dido: DidoGeometry, displacement: torch.Tensor, ell: torch.Tensor, coeff: torch.Tensor
):
    """Conservative rectangular outer bound from 2D projections in 3D."""
    d = displacement.to(torch.float64)
    e = ell.to(torch.float64)
    c = coeff.to(torch.float64)
    if d.shape[-1] != 3 or c.shape[-1] != 3:
        raise ValueError("Only d=3 supported")
    r = torch.stack(
        [
            torch.linalg.vector_norm(d[..., [0, 1]], dim=-1),
            torch.linalg.vector_norm(d[..., [0, 2]], dim=-1),
            torch.linalg.vector_norm(d[..., [1, 2]], dim=-1),
        ],
        dim=-1,
    )
    remaining = torch.stack([d[..., 2], d[..., 1], d[..., 0]], dim=-1)
    ep = torch.sqrt((e[..., None].square() - remaining.square()).clamp_min(0))
    return (dido.area(r, ep) * c.abs()).sum(-1).to(displacement.dtype)


@dataclass
class Core:
    logits: torch.Tensor  # [C]
    coeff: torch.Tensor  # [G,C,3] — transported brackets per gap and logit
    increments: torch.Tensor  # [G,3]


class Certificate3D:
    def __init__(self, model, device, dido_steps=45001):
        self.model = model
        self.device = torch.device(device)
        self.dido = DidoGeometry(device, steps=dido_steps)
        self.cache = {}

    def reset(self):
        self.cache.clear()

    def core(self, sk: Skeleton) -> Core:
        key = tuple(int(i) for i in sk.t_idx.tolist())
        if key in self.cache:
            return self.cache[key]
        with torch.enable_grad():
            states, output = self.model.integrate(sk.observations.unsqueeze(0), return_states=True)
            C = output.shape[-1]
            eye = torch.eye(C, device=self.device, dtype=output.dtype).unsqueeze(1)
            grads = torch.autograd.grad(
                output,
                tuple(states[1:]),
                grad_outputs=eye,
                is_grads_batched=True,
                retain_graph=False,
                create_graph=False,
            )
        with torch.no_grad():
            all_c = []
            for i, g in enumerate(grads):
                bracket = self.model.field.all_brackets(states[i][0].detach())  # [3,H]
                all_c.append(g[:, 0, :] @ bracket.T)  # [C,3]
            core = Core(
                output[0].detach(), torch.stack(all_c), torch.diff(sk.observations, dim=0).detach()
            )
            self.cache[key] = core
        return core

    def geometry(self, sk: Skeleton, L: torch.Tensor):
        if len(L) != len(sk.t_idx) - 1:
            raise ValueError("L is not per-gap")
        ell = L.to(torch.float64) * torch.diff(sk.time.to(torch.float64))
        chord = torch.linalg.vector_norm(
            torch.diff(sk.observations.to(torch.float64), dim=0), dim=-1
        )
        if bool((chord > ell * (1 + 1e-9) + 1e-10).any()):
            raise InfeasibleSkeleton("Observed chord exceeds local speed bound after measurement")
        return ell, chord

    def local(self, sk: Skeleton, L: torch.Tensor, pair: tuple[int, int]):
        core = self.core(sk)
        ell, chord = self.geometry(sk, L)
        coeff = core.coeff[:, pair[0]] - core.coeff[:, pair[1]]
        d = core.increments
        out = {
            "joint": joint_support(self.dido, d, ell, coeff),
            "box": box_support(self.dido, d, ell, coeff),
            "area": self.dido.area(chord, ell).to(d.dtype),
            "sensitivity": torch.linalg.vector_norm(coeff, dim=-1),
            "coeff": coeff,
        }
        return core, out

    def multiclass_score(self, sk: Skeleton, L: torch.Tensor, gamma: float = 0.5, tau: float = 1.0):
        core = self.core(sk)
        ell, _ = self.geometry(sk, L)
        a = int(core.logits.argmax())
        rivals = torch.tensor([k for k in range(len(core.logits)) if k != a], device=self.device)
        coeff = core.coeff[:, a, None, :] - core.coeff[:, rivals, :]
        local = joint_support(self.dido, core.increments[:, None, :], ell[:, None], coeff)
        width = local.sum(0)
        margin = core.logits[a] - core.logits[rivals]
        vulnerability = width - margin
        before = tau * torch.logsumexp(vulnerability / tau, dim=0)
        after = tau * torch.logsumexp((vulnerability[None, :] - gamma * local) / tau, dim=1)
        return before - after, {
            "vulnerability": float(vulnerability.max()),
            "anchor": a,
            "current_competitor": int(rivals[vulnerability.argmax()]),
        }
