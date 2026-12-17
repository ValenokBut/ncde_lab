import torch

from ncde.brackets import brackets_batch, score_from_target
from ncde.model import NeuralCDE


def test_batch_bracket_equals_original():
    torch.manual_seed(4)
    model = NeuralCDE(4, hidden=7, width=9, channels=3, max_dx=1.0, min_substeps=1)
    z = torch.randn(2, 3, 7)
    out = brackets_batch(model.field, z)
    assert out.shape == (2, 3, 3, 7)
    for i in range(2):
        for j in range(3):
            single = model.field.all_brackets(z[i, j])
            assert torch.allclose(out[i, j], single, atol=1e-6, rtol=1e-5)
            for k, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)]):
                jvp = model.field.jvp_bracket(z[i, j], a, b)
                assert torch.allclose(out[i, j, k], jvp, atol=1e-6, rtol=1e-5)


def test_autograd_through_regularizer():
    torch.manual_seed(5)
    model = NeuralCDE(4, hidden=8, width=12, channels=3, max_dx=1.0, min_substeps=1)
    g = 3
    q = 3
    path = torch.randn(2, g * q + 1, 3) * 0.15
    wdx = torch.randn(2, g, 3) * 0.2
    amp = torch.full((2, g), 0.02)
    states, logits = model.integrate(path, True)
    from ncde.brackets import hutchinson_variance_reg

    reg = hutchinson_variance_reg(model, states, logits, q, wdx, amp)
    assert reg.isfinite()
    reg.backward()
    assert model.field.fc1.weight.grad is not None
    assert torch.isfinite(model.field.fc1.weight.grad).all()


def test_bracket_v_exact_dido_area_first_variation():
    # This is a local Taylor check, not a uniform CDE guarantee.
    torch.manual_seed(8)
    model = NeuralCDE(4, hidden=9, width=14, channels=3, max_dx=0.3, min_substeps=2)
    q = 9
    ts = torch.linspace(0, 1, 2 * q + 1)
    dx1 = torch.tensor([0.15, 0.05, 0.02])
    dx2 = torch.tensor([0.1, -0.04, 0.08])
    base = torch.stack(
        [ts[i] * 2 * dx1 if i <= q else dx1 + (ts[i] * 2 - 1) * dx2 for i in range(2 * q + 1)]
    )[None]
    states, logits = model.integrate(base, return_states=True)
    marg = logits[:, 0] - logits[:, 1]
    wdx = torch.stack([dx1, dx2])[None]
    amp = torch.tensor([[0.02, 0.02]])
    c, w, h = score_from_target(model, states, marg, q, wdx, amp)
    direction = w / (w.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    from ncde.robustness.geometry import bump_add

    coeff = torch.zeros((1, 2, 3))
    coeff[0, 0] = 0.01 * direction.detach()[0, 0]
    mplus = (
        model.integrate(bump_add(base, coeff, q))[:, 0]
        - model.integrate(bump_add(base, coeff, q))[:, 1]
    )
    mminus = (
        model.integrate(bump_add(base, -coeff, q))[:, 0]
        - model.integrate(bump_add(base, -coeff, q))[:, 1]
    )
    predicted = 2 * 0.01 * (16 / 35) * w[0, 0].norm()
    # orientation + reduces margin, so mminus-mplus positive when c is nonzero.
    assert torch.allclose(mminus - mplus, predicted[None], rtol=0.12, atol=2e-6)
