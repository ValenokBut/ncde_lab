from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ncde.active.methods import PROTOCOLS
from ncde.active.statistics import paired
from ncde.bounds.tightness import run
from ncde.brackets import brackets_batch, score_from_target
from ncde.cli import COMMANDS, main
from ncde.model import NeuralCDE
from ncde.replay import replay
from ncde.verify import verify


@pytest.mark.parametrize("command", COMMANDS)
def test_help_is_available(command):
    with pytest.raises(SystemExit) as result:
        main([command, "--help"])
    assert result.value.code == 0


def test_archived_tables():
    df = verify(Path("reference"), bootstrap=False)
    assert df.status.value_counts().to_dict() == {"match": 230, "rounding": 3, "missing": 32}
    assert set(df[df.status == "missing"].table) == {"magnet-active"}


def test_paired_trajectory_bootstrap():
    root = Path("reference/active")
    stats = paired(pd.read_csv(root / "per_sample_auc.csv"))
    pd.testing.assert_frame_equal(
        stats, pd.read_csv(root / "active_paired_statistics.csv"), rtol=0, atol=1e-12
    )


def test_tightness_excludes_degenerate_secants(tmp_path):
    result = run(tmp_path, 0, False, 20, Path("reference/coverage"))
    assert result.query('method=="secant"').real_tightness_std_over_cert_width.isna().all()
    np.testing.assert_allclose(
        result.query('method=="local_95"').real_tightness_std_over_cert_width,
        [0.005266, 0.006554],
        atol=1e-6,
    )


def test_checkpoints_match_archived_predictions():
    result = replay(Path("reference"), 1)
    assert (result.prediction == result.saved).all()
    assert result.abs_nll_diff.max() < 1e-4


def test_directional_hotspot_formula():
    torch.manual_seed(7)
    model = NeuralCDE(4, hidden=8, width=10).double()
    path = torch.randn(1, 7, 3, dtype=torch.float64) * 0.1
    states, logits = model.integrate(path, return_states=True)
    target = logits[:, 0] - logits[:, 2]
    amp = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    dx = torch.randn(1, 2, 3, dtype=torch.float64)
    c, _, gain = score_from_target(model, states, target, 3, dx, amp)
    for i, index in enumerate((0, 3)):
        adj = torch.autograd.grad(target.sum(), states[index], retain_graph=True)[0]
        brackets = brackets_batch(model.field, states[index])
        torch.testing.assert_close(c[0, i], brackets[0] @ adj[0])
    dual = torch.stack([c[..., 2], -c[..., 1], c[..., 0]], -1)
    expected = amp * torch.linalg.cross(dual, dx).norm(dim=-1) * 16 / 35
    torch.testing.assert_close(gain, expected)
    _, _, zero = score_from_target(model, states, target, 3, dual, amp)
    assert zero.abs().max() < 1e-15 and dual.norm() > 0


def test_numerical_examples(tmp_path):
    main(["theory", "--out", str(tmp_path)])
    frame = pd.read_csv(tmp_path / "rates.csv").set_index("theorem")
    np.testing.assert_allclose(
        frame.log_slope.loc[["T1", "T2", "T3b", "T3c"]], [-2, -2, -1, -2], atol=0.01
    )


def test_active_requires_existing_weights(tmp_path):
    with pytest.raises(SystemExit) as result:
        main(["active", "--checkpoint-root", str(tmp_path), "--out", str(tmp_path / "out")])
    assert result.value.code == 2
    assert not list(tmp_path.rglob("*.pt"))


def test_train_one_checkpoint_and_reuse_all_protocols(tmp_path):
    shared = ["--synthetic", "--device", "cpu", "--checkpoint-root", str(tmp_path / "runs")]
    main(
        [
            "train",
            "--train-mode",
            "mixed",
            "--interp",
            "cubic",
            "--epochs",
            "1",
            "--hidden",
            "8",
            "--width",
            "10",
            "--min-substeps",
            "1",
            "--grid",
            "24",
            "--train-only",
            *shared,
        ]
    )
    folder = tmp_path / "runs/mixed/cubic/seed_0"
    assert (folder / "best.pt").is_file() and not (folder / "test.csv").exists()
    for name, methods in PROTOCOLS.items():
        out = tmp_path / name
        args = [
            "active",
            "--protocol",
            name,
            "--modes",
            "mixed",
            "--interps",
            "cubic",
            "--samples",
            "2",
            "--extra",
            "2",
            "--score-steps",
            "3",
            "--out",
            str(out),
            *shared,
        ]
        main(args)
        frame = pd.read_csv(out / "per_sample_auc.csv")
        assert set(frame.policy) == set(methods)
        assert len(frame) == 2 * len(methods)
        decisions = pd.read_csv(out / "mixed/cubic/seed_0/decisions.csv")
        assert len(decisions) == 4 * len(methods)
        if name == "frozen":
            np.testing.assert_allclose(
                frame.query('policy=="joint_multiclass"').sort_values("sample").nll_auc,
                [1.07645243, 1.97205833],
                atol=1e-5,
            )
        main([*args, "--eval-only"])
        pd.testing.assert_frame_equal(frame, pd.read_csv(out / "per_sample_auc.csv"))


def test_speed_and_acceleration_run_on_the_same_record(tmp_path):
    main(
        [
            "diagnostics",
            "--synthetic",
            "--samples",
            "1",
            "--nobs",
            "9",
            "--alphas",
            "0.1",
            "--loop-alphas",
            "0.1",
            "--L-methods",
            "local_90,local_95",
            "--M-methods",
            "accel_cal95",
            "--combine-all",
            "--dido-steps",
            "1001",
            "--device",
            "cpu",
            "--out",
            str(tmp_path),
        ]
    )
    frame = pd.read_csv(tmp_path / "all_per_sample.csv").set_index("method")
    assert len(frame) == 5 and frame["sample"].nunique() == 1
    assert (
        frame.loc["combined_cal95", "R"]
        <= min(frame.loc["speed_local_95", "R"], frame.loc["accel_cal95", "R"]) + 1e-8
    )


def test_speed_calibration_sample_size():
    from ncde.bounds.speed import check_calibration_size

    with pytest.raises(ValueError, match="99"):
        check_calibration_size(["local_99"], 98)
    check_calibration_size(["local_99", "accel_cal90"], 99)
