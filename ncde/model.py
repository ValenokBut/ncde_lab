"""Three-channel neural CDE with an adaptive RK4 solver."""

from __future__ import annotations

import torch
from torch import nn


class NeuralField(nn.Module):
    def __init__(self, hidden: int, width: int, gain: float = 0.5, channels: int = 3):
        super().__init__()
        self.hidden = hidden
        self.width = width
        self.gain = gain
        self.channels = channels
        self.fc1 = nn.Linear(hidden, width)
        self.fc2 = nn.Linear(width, hidden * channels)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.4)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z):
        is_vec = z.ndim == 1
        if is_vec:
            z = z[None, :]
        out = self.gain * self.fc2(torch.tanh(self.fc1(z))).reshape(
            z.shape[0], self.hidden, self.channels
        )
        return out[0] if is_vec else out

    def all_brackets(self, z: torch.Tensor):
        """Exact MLP brackets, shape [3,H] for d=3 and [1,H] for d=2.

        [Vj,Vk]=D Vk Vj - D Vj Vk; bracket order (01,02,12).
        """
        h = torch.tanh(self.fc1(z))
        dh = 1 - h.square()
        v = self.forward(z)  # [hidden,d]
        w = self.fc2.weight.reshape(self.hidden, self.channels, self.width)
        j = self.fc1.weight @ v  # [width,d]
        b = []
        for a in range(self.channels):
            for c in range(a + 1, self.channels):
                b.append(self.gain * (w[:, c, :] @ (dh * j[:, a]) - w[:, a, :] @ (dh * j[:, c])))
        return torch.stack(b, dim=0)

    def jvp_bracket(self, z: torch.Tensor, a: int, c: int):
        va = self.forward(z)
        fc = lambda y: self.forward(y)[:, c]
        fa = lambda y: self.forward(y)[:, a]
        return torch.func.jvp(fc, (z,), (va[:, a],))[1] - torch.func.jvp(fa, (z,), (va[:, c],))[1]


class NeuralCDE(nn.Module):
    def __init__(
        self,
        classes: int,
        hidden: int = 32,
        width: int = 64,
        max_dx: float = 0.35,
        min_substeps: int = 2,
        channels: int = 3,
        *,
        endpoint=True,
    ):
        super().__init__()
        self.hidden = hidden
        self.max_dx = float(max_dx)
        self.min_substeps = int(min_substeps)
        self.channels = channels
        self.initial = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh())
        self.field = NeuralField(hidden, width, channels=channels)
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, classes)
        )
        self.endpoint_head = nn.Linear(2 * channels, classes)
        if not endpoint:
            self.endpoint_head = ZeroEndpoint(classes)

    def integrate(self, x: torch.Tensor, return_states: bool = False, max_dx: float | None = None):
        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError(f"Input must be [B,T,{self.channels}]")
        limit = self.max_dx if max_dx is None else float(max_dx)
        z = self.initial(x[:, 0, :])
        states = [z] if return_states else None
        dx = x[:, 1:, :] - x[:, :-1, :]
        # CUDA->CPU sync just once for all adaptive RK4 segment counts.
        steps = (
            torch.clamp(
                torch.ceil(torch.linalg.vector_norm(dx.detach(), dim=-1).amax(dim=0) / limit),
                min=self.min_substeps,
            )
            .to(torch.int64)
            .cpu()
            .tolist()
        )
        for i, n_steps in enumerate(steps):
            inc = dx[:, i, :] / n_steps
            for _ in range(n_steps):

                def f(state):
                    return (self.field(state) * inc[:, None, :]).sum(-1)

                k1 = f(z)
                k2 = f(z + 0.5 * k1)
                k3 = f(z + 0.5 * k2)
                k4 = f(z + k3)
                z = z + (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if return_states:
                states.append(z)
        logits = self.readout(z) + self.endpoint_head(torch.cat([x[:, 0, :], x[:, -1, :]], dim=-1))
        return (states, logits) if return_states else logits


class ZeroEndpoint(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return torch.zeros(x.shape[0], self.n, device=x.device, dtype=x.dtype)
