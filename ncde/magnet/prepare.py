"""Deterministic, condition-disjoint MagNet cross-material split from local Parquet shards.
No HuggingFace datasets dependency. No test signal used for calibration or method tuning.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def hdigest(*args) -> str:
    return hashlib.sha256("||".join(map(str, args)).encode()).hexdigest()


def condition_key(r: dict) -> str:
    """Predeclared coarse operating-condition grouping (not necessarily independent replicates).

    Frequency 1/2 octave, T=10 deg C, flux=25 mT, Hdc=15 A/m,
    duty +/− 0.1 bins. Nulls recorded explicitly.
    """

    def rounded(value, step):
        try:
            v = float(value)
            return str(int(round(v / step))) if math.isfinite(v) else "NA"
        except (ValueError, TypeError):
            return "NA"

    f = r.get("frequency_hz")
    fb = (
        str(int(round(2 * math.log2(float(f) / 50000)))) if f is not None and float(f) > 0 else "NA"
    )
    return "|".join(
        (
            str(r.get("excitation_type") or "NA"),
            fb,
            rounded(r.get("temperature_c"), 10),
            rounded(r.get("flux_density_t"), 0.025),
            rounded(r.get("h_dc_a_per_m"), 15),
            rounded(r.get("duty_positive"), 0.1),
            rounded(r.get("duty_negative"), 0.1),
        )
    )


def balanced_take(grouped: dict[str, list[dict]], n: int, seed: int, role: str) -> list[dict]:
    """Round-robin through deterministic hashed groups to diversify conditions."""
    groups = []
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda r: hdigest(seed, role, r["measurement_id"]))
        groups.append([key, ordered])
    groups.sort(key=lambda x: hdigest(seed, role, x[0]))
    chosen = []
    while len(chosen) < n:
        progressed = False
        for key, pool in groups:
            if pool and len(chosen) < n:
                chosen.append(pool.pop())
                progressed = True
        if not progressed:
            break
    if len(chosen) != n:
        raise ValueError(f"Only {len(chosen)} eligible rows for {role}, need {n}")
    return chosen


def extract(args, out: Path) -> tuple[Path, Path, dict]:
    import pyarrow.parquet as pq

    paths = sorted(Path(args.data_dir).glob("part-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Missing part-*.parquet under {args.data_dir} for {args.material}")
    scalar = Path(args.scalar)
    if not scalar.is_file():
        raise FileNotFoundError(f"Missing metadata {scalar}")
    testfile = out / f"{args.material}_heldout_test.npz"
    calibfile = out / f"{args.material}_calibration.npz"
    splitfile = out / "split_manifest.json"
    input_fingerprint = {
        "material": args.material,
        "seed": args.seed,
        "n_test": args.n_test,
        "n_calib": args.n_calib,
        "scalar": {
            "path": str(scalar.resolve()),
            "size": scalar.stat().st_size,
            "sha256": file_sha256(scalar),
        },
        "sequence_files": [
            {"path": str(p.resolve()), "size": p.stat().st_size, "sha256": file_sha256(p)}
            for p in paths
        ],
        "condition_key": "excitation;frequency 1/2oct;temp 10C;flux 25mT;Hdc 15A/m;duties 0.1",
        "test_group_allocation": "sha256(group) modulo 4 == 0",
    }
    if splitfile.exists():
        saved = json.loads(splitfile.read_text())
        if saved["inputs"] != input_fingerprint:
            raise RuntimeError(
                "Output directory contains a DIFFERENT split setup. Use a new --out path."
            )
        if not testfile.is_file() or not calibfile.is_file():
            raise RuntimeError("Split manifest exists but corresponding NPZ files are missing.")
        print(f"Reusing held-out split: {testfile.name}, {calibfile.name}", flush=True)
        return testfile, calibfile, saved

    print("Reading available local sequence IDs (no full waveform arrays)...", flush=True)
    available = set()
    for p in paths:
        parquet = pq.ParquetFile(str(p))
        ids = set()
        for batch in parquet.iter_batches(batch_size=50000, columns=["measurement_id"]):
            ids.update(batch.column("measurement_id").to_pylist())
        print(f"  {p.name}: {len(ids):,} sequence IDs", flush=True)
        if available.intersection(ids):
            raise RuntimeError("Duplicate measurement_id across input sequence shards.")
        available.update(ids)

    wanted_cols = [
        "measurement_id",
        "material",
        "quality_accepted",
        "source_id",
        "source_record_index",
        "excitation_type",
        "frequency_hz",
        "temperature_c",
        "flux_density_t",
        "h_dc_a_per_m",
        "duty_positive",
        "duty_negative",
        "volumetric_loss_w_per_m3",
    ]
    metadata = {}
    pf = pq.ParquetFile(str(scalar))
    missing = set(wanted_cols) - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing expected scalar fields {sorted(missing)}")
    local_counts = Counter()
    for batch in pf.iter_batches(batch_size=65536, columns=wanted_cols):
        for row in batch.to_pylist():
            mid = row["measurement_id"]
            if mid not in available or not row["quality_accepted"]:
                continue
            local_counts[str(row["material"])] += 1
            if row["material"] == args.material:
                if mid in metadata:
                    raise RuntimeError(f"Duplicate scalar measurement_id: {mid}")
                metadata[mid] = row
    print("Accepted local waveforms by material:", dict(local_counts.most_common(12)), flush=True)
    if len(metadata) < args.n_test + args.n_calib:
        raise RuntimeError(
            f"Found only {len(metadata):,} accepted {args.material} rows across LOCAL sequence files; "
            f"need >= {args.n_test + args.n_calib:,}. Download an additional sequence shard "
            "(start with part-00011, then part-00010) and re-run. "
            "No test was performed."
        )

    grouping = defaultdict(list)
    for r in metadata.values():
        r["condition_group"] = condition_key(r)
        grouping[r["condition_group"]].append(r)
    test_groups = {
        k: v
        for k, v in grouping.items()
        if int(hdigest("frozen-split-v1", args.seed, k)[:8], 16) % 4 == 0
    }
    cal_groups = {k: v for k, v in grouping.items() if k not in test_groups}
    nte = sum(map(len, test_groups.values()))
    ncal = sum(map(len, cal_groups.values()))
    print(
        f"Condition-disjoint split: {len(test_groups)} held-out groups / {nte} rows; "
        f"{len(cal_groups)} calibration groups / {ncal} rows.",
        flush=True,
    )
    if len(test_groups) < 12 or nte < args.n_test or ncal < args.n_calib:
        raise RuntimeError(
            f"Insufficient condition-disjoint rows/groups for prespecified split: "
            f"test groups={len(test_groups)}, test rows={nte}, calibration rows={ncal}. "
            "Download another shard; do not relax the split after viewing outcomes."
        )
    test_rows = balanced_take(test_groups, args.n_test, args.seed, "test")
    cal_rows = balanced_take(cal_groups, args.n_calib, args.seed, "calib")
    all_selected = {r["measurement_id"]: r for r in test_rows + cal_rows}
    if len(all_selected) != args.n_test + args.n_calib:
        raise AssertionError("Overlapping calibration and test measurement IDs")
    if {r["condition_group"] for r in test_rows} & {r["condition_group"] for r in cal_rows}:
        raise AssertionError("Overlapping calibration and test condition groups")

    print(
        f"Loading only {len(all_selected):,} selected waveforms from {len(paths)} shard(s)...",
        flush=True,
    )
    wavs = {}
    for p in paths:
        for batch in pq.ParquetFile(str(p)).iter_batches(
            batch_size=256, columns=["measurement_id", "b_t", "h_a_per_m"]
        ):
            for row in batch.to_pylist():
                mid = row["measurement_id"]
                if mid not in all_selected:
                    continue
                b = np.asarray(row["b_t"], dtype=np.float64)
                h = np.asarray(row["h_a_per_m"], dtype=np.float64)
                if (
                    b.shape != (1024,)
                    or h.shape != (1024,)
                    or not np.isfinite(b).all()
                    or not np.isfinite(h).all()
                ):
                    raise ValueError(f"Nonfinite/wrong-length accepted waveform {mid}")
                wavs[mid] = (b, h)
    if len(wavs) != len(all_selected):
        raise RuntimeError(f"Only read {len(wavs)}/{len(all_selected)} selected sequence IDs")

    def save(rows, path):
        np.savez_compressed(
            path,
            B=np.stack([wavs[r["measurement_id"]][0] for r in rows]),
            H=np.stack([wavs[r["measurement_id"]][1] for r in rows]),
            measurement_id=np.array([r["measurement_id"] for r in rows]),
            material=np.array([r["material"] for r in rows]),
            source_id=np.array([r["source_id"] or "" for r in rows]),
            source_record_index=np.array([r["source_record_index"] for r in rows], dtype=np.int64),
            condition_group=np.array([r["condition_group"] for r in rows]),
            excitation_type=np.array([r["excitation_type"] for r in rows]),
            temperature_c=np.array([r["temperature_c"] for r in rows], dtype=float),
            flux_density_t=np.array([r["flux_density_t"] for r in rows], dtype=float),
            frequency_hz=np.array([r["frequency_hz"] for r in rows], dtype=float),
            volumetric_loss_w_per_m3=np.array(
                [r["volumetric_loss_w_per_m3"] for r in rows], dtype=float
            ),
        )

    save(test_rows, testfile)
    save(cal_rows, calibfile)
    manifest = {
        "inputs": input_fingerprint,
        "n_test": len(test_rows),
        "n_calib": len(cal_rows),
        "test_groups": len({r["condition_group"] for r in test_rows}),
        "calibration_groups": len({r["condition_group"] for r in cal_rows}),
        "test_id_sha256": hdigest(*[r["measurement_id"] for r in test_rows]),
        "calibration_id_sha256": hdigest(*[r["measurement_id"] for r in cal_rows]),
        "test_conditions_sha256": hdigest(*sorted({r["condition_group"] for r in test_rows})),
        "calibration_conditions_sha256": hdigest(*sorted({r["condition_group"] for r in cal_rows})),
        "test_excitation": dict(Counter(r["excitation_type"] for r in test_rows)),
        "calibration_excitation": dict(Counter(r["excitation_type"] for r in cal_rows)),
        "source_ids": sorted({str(r["source_id"]) for r in test_rows}),
    }
    # Save manifest last: existence means complete validated output set.
    splitfile.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Saved {testfile} and {calibfile}", flush=True)
    return testfile, calibfile, manifest
