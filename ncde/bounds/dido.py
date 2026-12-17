"""Independent planar CDE geometric certificate and GPU batch-VJP sensitivities.

All recorded leading-order certificates are approximations, not guaranteed
strict output bounds without theorem-level remainder estimates.
"""

from __future__ import annotations

import math

import torch


class InfeasibleSkeleton(ValueError):
    pass


class DidoGeometry:
    """Tabulated inverse θ -> 2sin(θ/2)/θ, with tight numerical precision.

    For any ell >= r >= 0:
      A_star = ell^2 * (theta - sin(theta))/(2theta^2)
    theta in [0,2pi], rho=r/ell=2sin(theta/2)/theta.
    """

    def __init__(self, device, steps=100001):
        self.device = torch.device(device)
        theta = torch.linspace(1e-6, 2 * math.pi, steps, device=device, dtype=torch.float64)
        rho = (2 * torch.sin(theta / 2) / theta).flip(0).contiguous()
        area = ((theta - torch.sin(theta)) / (2 * theta * theta)).flip(0).contiguous()
        # Stable theta ~ 0 series.
        small = theta < 0.02
        area_unflip = area.flip(0)
        area_unflip[small] = theta[small] / 12 - theta[small] ** 3 / 240 + theta[small] ** 5 / 10080
        area = area_unflip.flip(0).contiguous()
        rho[0] = 0.0
        rho[-1] = 1.0
        area[0] = 1 / (4 * math.pi)
        area[-1] = 0.0
        self.rho = rho
        self.fraction = area

    def area(self, chord: torch.Tensor, ell: torch.Tensor):
        chord = chord.to(torch.float64)
        ell = ell.to(torch.float64)
        if not bool(torch.isfinite(chord).all() and torch.isfinite(ell).all()):
            raise ValueError("Nonfinite lengths")
        if bool((ell < 0).any()):
            raise ValueError("Negative path length budget")
        bad = chord > ell * (1 + 1e-9) + 1e-10
        if bool(bad.any()):
            raise InfeasibleSkeleton(
                "Observed chord exceeds allowed L_i h_i: regularity assumption violated"
            )
        rho = torch.where(ell > 0, chord / ell.clamp_min(1e-30), torch.zeros_like(ell)).clamp(
            0.0, 1.0
        )
        ind = torch.searchsorted(self.rho.contiguous(), rho.contiguous()).clamp(
            1, len(self.rho) - 1
        )
        left = ind - 1
        rho0 = self.rho[left]
        rho1 = self.rho[ind]
        weight = (rho - rho0) / (rho1 - rho0).clamp_min(1e-30)
        f = self.fraction[left] + weight * (self.fraction[ind] - self.fraction[left])
        return (ell * ell * f).to(chord.dtype)
