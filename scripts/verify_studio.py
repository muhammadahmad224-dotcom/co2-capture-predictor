#!/usr/bin/env python3
"""Reproducible checks for the 3D studio and its screening simulations.

Run from the project root:

    .venv/bin/python scripts/verify_studio.py

The script uses the real model, metadata and dataset. It checks for NaNs,
mass-balance closure, grid sensitivity and the expected direction of the
packed-bed and control results. It exits non-zero if any check fails.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import viz3d  # noqa: E402


def build_design(model, metadata, dataset):
    feature_columns = list(metadata["feature_columns"])
    prepared = viz3d.prepare_dataset(dataset, metadata)
    usable = prepared.dropna(subset=feature_columns + [viz3d.TARGET])
    if usable.empty:
        raise RuntimeError("No complete dataset row is available.")
    median = float(usable[viz3d.TARGET].median())
    return usable.iloc[
        (usable[viz3d.TARGET] - median).abs().argsort()[:1]
    ][feature_columns].reset_index(drop=True)


def finite(*arrays):
    for array in arrays:
        if not np.all(np.isfinite(np.asarray(array, dtype=float))):
            return False
    return True


def main():
    warnings.filterwarnings("ignore")

    model = joblib.load(ROOT / "outputs" / "best_model.joblib")
    metadata = json.loads(
        (ROOT / "outputs" / "model_metadata.json").read_text(encoding="utf-8")
    )
    dataset = pd.read_csv(ROOT / "dataset.csv")
    base = build_design(model, metadata, dataset)
    prediction = float(model.predict(base)[0])

    checks = []

    def check(name, passed, detail):
        checks.append((name, bool(passed), detail))

    # ------------------------------------------------------------------
    # 1. Response surface
    # ------------------------------------------------------------------
    surface = viz3d.response_surface(
        model,
        base,
        dataset,
        "Organic Content on Adsorbent Basis (%)",
        "CO2 Concentration (vol%)",
        points=24,
    )
    check(
        "Response surface is finite",
        finite(surface["z"]),
        f"{surface['z'].shape[0]} x {surface['z'].shape[1]} grid, "
        f"z = {np.nanmin(surface['z']):.3f}–{np.nanmax(surface['z']):.3f} mmol/g",
    )

    # ------------------------------------------------------------------
    # 2. PCA design space
    # ------------------------------------------------------------------
    space = viz3d.design_space(model, metadata, dataset, base, n_neighbours=5)
    explained = float(np.sum(space["explained"])) * 100.0
    check(
        "Design-space projection is finite",
        finite(space["coords"]) and finite(space["current"]),
        f"{space['coords'].shape[0]} designs, {explained:.1f}% variance in three axes",
    )

    # ------------------------------------------------------------------
    # 3. Packed bed: default, mass balance and grid sensitivity
    # ------------------------------------------------------------------
    default_kwargs = dict(
        q_eq_mmol_g=prediction,
        feed_co2_pct=10.0,
        flow_ml_min=100.0,
        temperature_c=40.0,
        k_ldf_s=0.005,
    )
    column = viz3d.column_simulation(**default_kwargs)
    metrics = column["metrics"]
    check(
        "Breakthrough arrays are finite",
        finite(column["t_min"], column["c_out"], column["q_mean"], column["q_profiles"]),
        f"breakthrough = {metrics['breakthrough_min']:.1f} min, "
        f"saturation = {metrics['saturation_min']:.1f} min",
    )
    check(
        "Mass balance closes within 1%",
        abs(metrics["mass_balance_pct"]) < 1.0,
        f"closure error = {metrics['mass_balance_pct']:+.2f}%",
    )
    check(
        "5% breakthrough is reached",
        bool(metrics["reached_breakthrough"]),
        f"utilisation at breakthrough = {100.0 * metrics['utilisation']:.1f}%",
    )
    check(
        "Dry-ice mass equals captured CO2 mass",
        abs(metrics["dry_ice_per_cycle_kg"] * 1000.0 - metrics["co2_per_cycle_g"]) < 1e-9,
        f"{metrics['co2_per_cycle_g']:.2f} g CO2 per cycle",
    )

    coarse = viz3d.column_simulation(**default_kwargs, n_cells=24)
    relative = abs(
        coarse["metrics"]["breakthrough_min"] - metrics["breakthrough_min"]
    ) / max(metrics["breakthrough_min"], 1e-9)
    check(
        "Breakthrough is grid-insensitive",
        relative < 0.01,
        f"24 vs 48 cells differ by {100.0 * relative:.2f}%",
    )

    # ------------------------------------------------------------------
    # 4. Physical direction checks
    # ------------------------------------------------------------------
    fast_flow = viz3d.column_simulation(**{**default_kwargs, "flow_ml_min": 200.0})
    check(
        "Higher flow shortens breakthrough",
        fast_flow["metrics"]["breakthrough_min"] < metrics["breakthrough_min"],
        f"{metrics['breakthrough_min']:.1f} min at 100 mL/min vs "
        f"{fast_flow['metrics']['breakthrough_min']:.1f} min at 200 mL/min",
    )

    slow_kinetics = viz3d.column_simulation(**{**default_kwargs, "k_ldf_s": 0.001})
    narrow = metrics["saturation_min"] - metrics["breakthrough_min"]
    broad = (
        slow_kinetics["metrics"]["saturation_min"]
        - slow_kinetics["metrics"]["breakthrough_min"]
    )
    check(
        "Higher LDF coefficient sharpens the front",
        narrow < broad,
        f"front width {narrow:.1f} min at k=0.005 vs {broad:.1f} min at k=0.001",
    )

    # ------------------------------------------------------------------
    # 5. Regeneration control with a heat-loss step
    # ------------------------------------------------------------------
    control = viz3d.regeneration_simulation(
        q0_mmol_g=prediction,
        mass_kg=0.20,
        t_initial_c=50.0,
        t_set_c=110.0,
        heater_max_w=900.0,
        ua_w_k=3.5,
        disturbance=True,
        duration_min=60.0,
    )
    pid = control["pid"]
    open_loop = control["open_loop"]
    check(
        "Control traces are finite",
        finite(
            pid["temperature"],
            pid["power"],
            pid["loading"],
            pid["purity"],
            open_loop["temperature"],
            open_loop["power"],
            open_loop["loading"],
            open_loop["purity"],
        ),
        f"PID overshoot = {pid['overshoot_c']:.1f} °C, "
        f"settling = {pid['settling_min']:.1f} min"
        if np.isfinite(pid["settling_min"])
        else "PID did not settle",
    )
    check(
        "PID rejects the disturbance better than the open loop",
        pid["desorbed_pct_final"] > open_loop["desorbed_pct_final"],
        f"desorbed {pid['desorbed_pct_final']:.1f}% (PID) vs "
        f"{open_loop['desorbed_pct_final']:.1f}% (open loop)",
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print()
    print("3D studio verification")
    print("=" * 72)
    print(f"Model prediction at the representative design: {prediction:.3f} mmol/g")
    print()
    failures = 0
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            failures += 1
        print(f"[{status}] {name}")
        print(f"       {detail}")
    print()
    print(f"{len(checks) - failures}/{len(checks)} checks passed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
