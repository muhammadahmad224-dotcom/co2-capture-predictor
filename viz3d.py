"""
3D visualisation and digital-twin helpers
=========================================
This module powers the **3D studio** tab. It contains no Streamlit code so the
same functions can be unit-tested or reused in a report.

Two kinds of output are produced:

1. **Data views** built from the trained model and the real dataset:
   - a 3D response surface of predicted capacity;
   - a 3D PCA map of the measured design space.

2. **Screening simulations** for the fixed-bed adsorber:
   - a 1-D two-phase (gas + solid) packed-bed model with a Langmuir isotherm
     and a linear driving force (LDF) mass-transfer approximation;
   - Ergun pressure drop and Wen-Yu minimum-fluidisation checks;
   - a lumped regeneration model with a PID heater controller.

All simulations are *screening* models, not validated plant data. The
assumptions and references are listed in ``docs/SIMULATION.md`` and in the
app's "Model assumptions" expander.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

R_GAS = 8.314462618  # J mol-1 K-1
M_GAS = 0.029  # kg mol-1, approximate flue-gas molar mass
GRAVITY = 9.81  # m s-2
TARGET = "CO2 Capacity (mmol/g)"

# ---------------------------------------------------------------------------
# Theme-aware plotting
# ---------------------------------------------------------------------------
_LIGHT = {
    "ink": "#1D1D1F",
    "ink_soft": "#424245",
    "muted": "#6E6E73",
    "grid": "#D2D2D7",
    "accent": "#0066CC",
    "accent2": "#5AC8FA",
    "good": "#1F7A33",
    "warn": "#9A4E00",
    "bad": "#C40012",
    "card": "#FBFBFD",
    "surface": "#F5F5F7",
}

_DARK = {
    "ink": "#F5F5F7",
    "ink_soft": "#D1D1D6",
    "muted": "#A1A1A6",
    "grid": "#3A3A3C",
    "accent": "#2997FF",
    "accent2": "#64D2FF",
    "good": "#30D158",
    "warn": "#FF9F0A",
    "bad": "#FF453A",
    "card": "#1C1C1E",
    "surface": "#0A0A0C",
}


def palette(theme_name: str) -> dict:
    """Return the plotting palette for ``light`` or ``dark``."""
    return _DARK if theme_name == "dark" else _LIGHT


def capacity_scale(theme_name: str):
    """Blue-to-amber scale that stays visible on both app backgrounds."""
    if theme_name == "dark":
        return [
            [0.00, "#123B6D"],
            [0.20, "#1E5AA8"],
            [0.40, "#2E9BD6"],
            [0.60, "#5AC8FA"],
            [0.78, "#7BE0C8"],
            [0.90, "#FFD166"],
            [1.00, "#FFB340"],
        ]
    return [
        [0.00, "#0B2E59"],
        [0.20, "#155A9E"],
        [0.40, "#0066CC"],
        [0.60, "#2E9BD6"],
        [0.78, "#5AC8FA"],
        [0.90, "#F2B84B"],
        [1.00, "#C46A00"],
    ]


def _font(p):
    return dict(
        family="Epilogue, SF Pro Display, Helvetica Neue, Arial, sans-serif",
        color=p["ink"],
        size=11,
    )


def _base_layout(p, height=520):
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_font(p),
        margin=dict(l=0, r=0, t=28, b=0),
        colorway=[p["accent"], p["accent2"], p["good"], p["warn"]],
        hoverlabel=dict(
            bgcolor=p["card"],
            bordercolor=p["grid"],
            font=dict(color=p["ink"], size=11),
        ),
        modebar=dict(
            bgcolor="rgba(0,0,0,0)",
            color=p["muted"],
            activecolor=p["accent"],
        ),
    )


def _scene_axis(title, p):
    return dict(
        title=dict(text=title, font=dict(size=11, color=p["muted"])),
        tickfont=dict(size=9, color=p["muted"]),
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        showbackground=False,
        backgroundcolor="rgba(0,0,0,0)",
    )


def _scene(p, x_title, y_title, z_title, aspect=None, camera=None):
    return dict(
        xaxis=_scene_axis(x_title, p),
        yaxis=_scene_axis(y_title, p),
        zaxis=_scene_axis(z_title, p),
        aspectmode="manual" if aspect else "cube",
        aspectratio=aspect or dict(x=1, y=1, z=1),
        camera=dict(eye=camera or dict(x=1.45, y=1.45, z=1.05)),
        dragmode="orbit",
    )


def _style_2d(fig, p):
    fig.update_xaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        tickfont=dict(size=9, color=p["muted"]),
        title_font=dict(size=11, color=p["muted"]),
        linecolor=p["grid"],
    )
    fig.update_yaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        tickfont=dict(size=9, color=p["muted"]),
        title_font=dict(size=11, color=p["muted"]),
        linecolor=p["grid"],
    )
    fig.update_layout(legend=dict(font=dict(size=9, color=p["ink_soft"])))


def _robust_range(dataset, feature):
    series = pd.to_numeric(dataset[feature], errors="coerce").dropna()
    if series.empty:
        return 0.0, 1.0
    low = float(series.quantile(0.05))
    high = float(series.quantile(0.95))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(series.min()), float(series.max())
    if high <= low:
        high = low + 1.0
    return low, high


def _normalise_amine_ratio(value):
    """Mirror the pipeline's ``parse_amine_ratio`` engineering step."""
    if pd.isna(value):
        return (np.nan, np.nan, np.nan)
    try:
        parts = [float(part) for part in str(value).strip().split(":")]
    except (TypeError, ValueError):
        return (np.nan, np.nan, np.nan)
    if len(parts) != 3:
        return (np.nan, np.nan, np.nan)
    total = sum(parts)
    if total <= 0:
        return (np.nan, np.nan, np.nan)
    return tuple(part / total for part in parts)


def prepare_dataset(dataset, metadata):
    """Recreate the pipeline feature engineering on the raw dataset.

    ``dataset.csv`` stores the amine blend as a text ratio such as
    ``"1.81:1.52:1"`` and uses ``0`` for an absent additive. The trained model
    expects three normalised fractions and the explicit ``"None"`` category, so
    the studio must apply the same transformation before it can transform rows
    with the model's preprocessor.
    """
    frame = dataset.copy()
    ratio_columns = [
        "Amine_Fraction_1",
        "Amine_Fraction_2",
        "Amine_Fraction_3",
    ]
    source = "1°, 2°, 3° Amine Ratio"
    if any(column not in frame.columns for column in ratio_columns) and source in frame.columns:
        parsed = frame[source].apply(
            lambda value: pd.Series(_normalise_amine_ratio(value))
        )
        parsed.columns = ratio_columns
        for column in ratio_columns:
            frame[column] = parsed[column]
    for column in ("Amine 2 or Additve 2", "Addtive 3"):
        if column in frame.columns:
            frame[column] = frame[column].apply(
                lambda value: "None"
                if str(value).strip() in {"0", "0.0"}
                else value
            )
    return frame


# ---------------------------------------------------------------------------
# 3D response surface
# ---------------------------------------------------------------------------
def response_surface(model, base_row, dataset, feature_x, feature_y, points=32):
    """Predict a capacity surface over two numeric features.

    Every other feature is held at the current Predict-tab design. The grid is
    restricted to the central 90% of each feature's training range to avoid
    presenting wild extrapolations as design guidance.
    """
    x_low, x_high = _robust_range(dataset, feature_x)
    y_low, y_high = _robust_range(dataset, feature_y)
    xs = np.linspace(x_low, x_high, points)
    ys = np.linspace(y_low, y_high, points)
    xx, yy = np.meshgrid(xs, ys)

    grid = base_row.loc[base_row.index.repeat(points * points)].copy().reset_index(drop=True)
    grid[feature_x] = xx.ravel()
    grid[feature_y] = yy.ravel()
    zz = np.asarray(model.predict(grid), dtype=float).reshape(points, points)

    current = base_row.iloc[[0]].copy()
    return {
        "x": xs,
        "y": ys,
        "z": zz,
        "x_label": str(feature_x),
        "y_label": str(feature_y),
        "x_range": (x_low, x_high),
        "y_range": (y_low, y_high),
        "current_x": float(current.iloc[0][feature_x]),
        "current_y": float(current.iloc[0][feature_y]),
        "current_z": float(model.predict(current)[0]),
        "x_feature": str(feature_x),
        "y_feature": str(feature_y),
    }


def response_surface_figure(data, theme_name, x_title, y_title):
    p = palette(theme_name)
    current_x = float(data["current_x"])
    current_y = float(data["current_y"])
    current_z = float(data["current_z"])

    figure = go.Figure()
    figure.add_trace(
        go.Surface(
            x=data["x"],
            y=data["y"],
            z=data["z"],
            colorscale=capacity_scale(theme_name),
            colorbar=dict(
                title=dict(text="mmol/g", side="right", font=dict(size=10, color=p["muted"])),
                tickfont=dict(size=9, color=p["muted"]),
                len=0.66,
                thickness=12,
                outlinewidth=0,
            ),
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor=p["muted"],
                    project=dict(z=True),
                )
            ),
            lighting=dict(ambient=0.55, diffuse=0.78, specular=0.18, roughness=0.6),
            hovertemplate=(
                f"{x_title}: %{{x:.3g}}<br>{y_title}: %{{y:.3g}}"
                "<br>Predicted: %{z:.3f} mmol/g<extra></extra>"
            ),
            name="Predicted capacity",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[current_x, current_x],
            y=[current_y, current_y],
            z=[float(np.nanmin(data["z"])), current_z],
            mode="lines",
            line=dict(color=p["accent"], width=3, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[current_x],
            y=[current_y],
            z=[current_z],
            mode="markers+text",
            marker=dict(
                size=7,
                color=p["ink"],
                symbol="diamond",
                line=dict(color=p["accent"], width=2),
            ),
            text=["Current design"],
            textposition="top center",
            textfont=dict(size=10, color=p["ink"]),
            hovertemplate=(
                "Current design<br>"
                f"{x_title}: {current_x:.3g}<br>{y_title}: {current_y:.3g}"
                f"<br>Predicted: {current_z:.3f} mmol/g<extra></extra>"
            ),
            showlegend=False,
        )
    )

    layout = _base_layout(p, height=560)
    layout.update(
        scene=_scene(p, x_title, y_title, "Predicted capacity (mmol/g)"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    figure.update_layout(**layout)
    return figure


# ---------------------------------------------------------------------------
# 3D design space
# ---------------------------------------------------------------------------
def design_space(model, metadata, dataset, base_row, n_neighbours=5):
    """Project the real dataset and the current design into three PCA axes."""
    feature_columns = list(metadata["feature_columns"])
    frame = prepare_dataset(dataset, metadata)
    needed = [column for column in feature_columns if column in frame.columns]
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise KeyError(
            "The dataset is missing model features: " + ", ".join(missing)
        )
    frame = frame.dropna(subset=[TARGET, *needed]).reset_index(drop=True)
    features = frame[needed]
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)

    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(transformed)

    current_transformed = preprocessor.transform(base_row[feature_columns])
    if hasattr(current_transformed, "toarray"):
        current_transformed = current_transformed.toarray()
    current = pca.transform(np.asarray(current_transformed, dtype=float))[0]

    distances = np.linalg.norm(coords - current, axis=1)
    order = np.argsort(distances)[: max(1, n_neighbours)]
    neighbour_columns = [
        column
        for column in (
            "Support",
            "Amine 1 or Additive 1",
            "Organic Content on Adsorbent Basis (%)",
            "CO2 Concentration (vol%)",
            "Adsorption Temperature (℃)",
            TARGET,
        )
        if column in frame.columns
    ]
    neighbours = frame.iloc[order][neighbour_columns].copy()
    neighbours["Distance"] = distances[order]

    labels = (
        frame["Support"].astype(str) + " · " + frame["Amine 1 or Additive 1"].astype(str)
        if {"Support", "Amine 1 or Additive 1"}.issubset(frame.columns)
        else pd.Series([f"Design {i + 1}" for i in range(len(frame))])
    )

    return {
        "coords": coords,
        "target": frame[TARGET].astype(float).to_numpy(),
        "current": current,
        "explained": pca.explained_variance_ratio_,
        "labels": labels.to_numpy(),
        "neighbours": neighbours,
        "current_prediction": float(model.predict(base_row)[0]),
    }


def design_space_figure(data, theme_name, capacity_label="Capacity"):
    p = palette(theme_name)
    coords = data["coords"]
    current = data["current"]
    explained = data["explained"]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers",
            marker=dict(
                size=3,
                opacity=0.68,
                color=data["target"],
                colorscale=capacity_scale(theme_name),
                colorbar=dict(
                    title=dict(text=capacity_label, side="right", font=dict(size=10, color=p["muted"])),
                    tickfont=dict(size=9, color=p["muted"]),
                    len=0.68,
                    thickness=12,
                    outlinewidth=0,
                ),
                line=dict(width=0),
            ),
            text=data["labels"],
            customdata=np.stack([data["target"]], axis=1),
            hovertemplate="%{text}<br>%{customdata[0]:.3f} mmol/g<extra></extra>",
            name="Measured designs",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[current[0]],
            y=[current[1]],
            z=[current[2]],
            mode="markers+text",
            marker=dict(
                size=9,
                color=p["ink"],
                symbol="diamond",
                line=dict(color=p["accent"], width=2),
            ),
            text=["Current design"],
            textposition="top center",
            textfont=dict(size=10, color=p["ink"]),
            hovertemplate=(
                "Current design<br>"
                f"Predicted: {data['current_prediction']:.3f} mmol/g<extra></extra>"
            ),
            name="Current design",
        )
    )

    layout = _base_layout(p, height=560)
    layout.update(
        scene=_scene(
            p,
            f"PC1 · {100 * explained[0]:.0f}%",
            f"PC2 · {100 * explained[1]:.0f}%",
            f"PC3 · {100 * explained[2]:.0f}%",
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    figure.update_layout(**layout)
    return figure


# ---------------------------------------------------------------------------
# Fixed-bed column simulation
# ---------------------------------------------------------------------------
def _gas_viscosity(temperature_k):
    """Sutherland's law for a nitrogen-like gas (Pa s)."""
    return 1.716e-5 * (temperature_k / 273.15) ** 1.5 * (383.55 / (temperature_k + 110.4))


def column_simulation(
    length_cm=30.0,
    diameter_cm=2.5,
    particle_mm=0.8,
    porosity=0.40,
    particle_density=1100.0,
    feed_co2_pct=10.0,
    flow_ml_min=100.0,
    temperature_c=40.0,
    pressure_bar=1.0,
    q_eq_mmol_g=2.0,
    k_ldf_s=0.005,
    regen_temp_c=100.0,
    heat_recovery_pct=0.0,
    dry_ice_kwh_kg=0.40,
    heat_of_adsorption_kj_mol=70.0,
    n_cells=48,
):
    """Run a 1-D isothermal packed-bed breakthrough simulation.

    The gas-phase balance is solved with first-order upwind advection and a
    Langmuir isotherm coupled to an LDF uptake rate. Output is a screening
    estimate, not a substitute for a measured breakthrough curve.
    """
    length = max(float(length_cm), 1.0) / 100.0
    diameter = max(float(diameter_cm), 0.2) / 100.0
    particle = max(float(particle_mm), 0.05) / 1000.0
    eps = float(np.clip(porosity, 0.20, 0.75))
    rho_p = max(float(particle_density), 200.0)
    q_eq = max(float(q_eq_mmol_g), 0.01)
    k_ldf = float(np.clip(k_ldf_s, 1e-6, 5.0))
    n_cells = int(np.clip(n_cells, 12, 120))

    area = math.pi * diameter**2 / 4.0
    flow = max(float(flow_ml_min), 1.0) * 1e-6 / 60.0  # m3 s-1
    u_s = flow / area  # superficial velocity, m s-1

    temperature_k = float(temperature_c) + 273.15
    pressure_pa = max(float(pressure_bar), 0.2) * 1e5
    y_feed = float(np.clip(feed_co2_pct, 0.001, 100.0)) / 100.0
    c_feed = y_feed * pressure_pa / (R_GAS * temperature_k)  # mol m-3
    c_feed = max(c_feed, 1e-9)

    mass_sorbent = area * length * (1.0 - eps) * rho_p  # kg
    q_max = max(q_eq * 1.25, q_eq + 0.2)  # mol kg-1, numerically mmol g-1
    b = 1.0 / (c_feed * (q_max / q_eq - 1.0))  # m3 mol-1
    b = max(b, 1e-12)

    dz = length / n_cells
    dt_cfl = 0.8 * eps * dz / max(u_s, 1e-12)
    dt_kin = 0.2 / k_ldf
    dt = max(min(dt_cfl, dt_kin), 1e-4)

    stoich_s = q_eq * mass_sorbent / (c_feed * flow)
    # A useful screening window has to cover the stoichiometric time, not just a
    # few minutes. Cap at 12 simulated hours so an accidental extreme input does
    # not lock the app.
    t_end = float(np.clip(2.0 * stoich_s, 600.0, 43200.0))
    n_steps = int(math.ceil(t_end / dt))
    max_steps = 90000
    if n_steps > max_steps:
        n_steps = max_steps
        t_end = n_steps * dt

    z = (np.arange(n_cells) + 0.5) * dz
    v_cell = area * dz
    solid_kg_cell = max((1.0 - eps) * rho_p * v_cell, 1e-15)
    c = np.zeros(n_cells)
    q = np.zeros(n_cells)
    c[0] = c_feed

    save_every = max(1, n_steps // 90)
    times = []
    c_out = []
    q_mean = []
    q_profiles = []
    c_profiles = []

    t = 0.0
    fed_mol = 0.0
    out_mol = 0.0
    t_bt = float("nan")
    t_sat = float("nan")
    q_bt = float("nan")
    c_prev = 0.0
    reached_bt = False
    reached_sat = False

    for step in range(n_steps + 1):
        if step % save_every == 0 or step == n_steps:
            times.append(t)
            c_out.append(c[-1] / c_feed)
            q_mean.append(float(q.mean()))
            q_profiles.append(q.copy())
            c_profiles.append(c.copy() / c_feed)

        if step == n_steps:
            break

        # Operator split: advect first, then transfer CO2 from gas to solid.
        # The uptake is capped by the CO2 actually present in the cell, so the
        # scheme cannot create capacity from nothing (the earlier explicit
        # update could remove more gas than the cell contained).
        c_old = c
        q_old = q
        c_adv = c_old.copy()
        c_adv[0] = c_feed
        if n_cells > 1:
            c_adv[1:] = c_old[1:] + dt * (u_s / eps) * (
                c_old[:-1] - c_old[1:]
            ) / dz
        c_adv = np.clip(c_adv, 0.0, c_feed)

        q_star = q_max * b * c_adv / (1.0 + b * c_adv)
        dq = k_ldf * (q_star - q_old) * dt
        gas_mol = c_adv * eps * v_cell
        dq = np.minimum(dq, gas_mol / solid_kg_cell)
        dq = np.maximum(dq, 0.0)
        q = np.clip(q_old + dq, 0.0, q_max)
        c = np.clip(
            (gas_mol - solid_kg_cell * dq) / (eps * v_cell), 0.0, c_feed
        )
        fed_mol += c_feed * flow * dt
        out_mol += c[-1] * flow * dt

        c_now = c[-1] / c_feed
        if not reached_bt and c_now >= 0.05:
            denominator = max(c_now - c_prev, 1e-12)
            t_bt = t + dt * (0.05 - c_prev) / denominator
            q_bt = float(q.mean())
            reached_bt = True
        if not reached_sat and c_now >= 0.95:
            denominator = max(c_now - c_prev, 1e-12)
            t_sat = t + dt * (0.95 - c_prev) / denominator
            reached_sat = True
        c_prev = c_now
        t += dt

    times = np.asarray(times, dtype=float)
    c_out = np.asarray(c_out, dtype=float)
    q_mean = np.asarray(q_mean, dtype=float)
    q_profiles = np.asarray(q_profiles, dtype=float)
    c_profiles = np.asarray(c_profiles, dtype=float)

    if not reached_bt:
        t_bt = float(times[-1])
        q_bt = float(q_mean[-1])
    if not reached_sat:
        t_sat = float(times[-1])

    # Ergun pressure drop and Wen-Yu minimum fluidisation.
    mu = _gas_viscosity(temperature_k)
    rho_g = pressure_pa * M_GAS / (R_GAS * temperature_k)
    dp_ergun = length * (
        150.0 * mu * u_s * (1.0 - eps) ** 2 / (eps**3 * particle**2)
        + 1.75 * rho_g * u_s**2 * (1.0 - eps) / (eps**3 * particle)
    )
    archimedes = rho_g * max(rho_p - rho_g, 1.0) * GRAVITY * particle**3 / mu**2
    re_mf = math.sqrt(33.7**2 + 0.0408 * archimedes) - 33.7
    u_mf = max(re_mf, 0.0) * mu / (rho_g * particle)
    u_ratio = u_s / u_mf if u_mf > 0 else float("inf")

    captured_mol = float(q.sum() * solid_kg_cell)
    mass_balance_pct = (
        100.0 * (captured_mol + out_mol - fed_mol) / fed_mol
        if fed_mol > 1e-12
        else float("nan")
    )
    co2_mol = max(q_bt, 0.0) * mass_sorbent  # mol captured per cycle at breakthrough
    co2_g = co2_mol * 44.01
    dry_ice_kg = co2_g / 1000.0
    sensible_kj = mass_sorbent * 1.0 * max(float(regen_temp_c) - float(temperature_c), 0.0)
    desorption_kj = co2_mol * max(float(heat_of_adsorption_kj_mol), 0.0)
    regen_kj = (sensible_kj + desorption_kj) * (1.0 - float(np.clip(heat_recovery_pct, 0.0, 90.0)) / 100.0)
    capture_kj_kg = regen_kj / (co2_mol * 0.04401) if co2_mol > 1e-12 else float("nan")
    dry_ice_kj_kg = max(float(dry_ice_kwh_kg), 0.0) * 3600.0
    total_kj_kg = capture_kj_kg + dry_ice_kj_kg if np.isfinite(capture_kj_kg) else float("nan")

    metrics = {
        "bed_length_cm": length * 100.0,
        "bed_diameter_cm": diameter * 100.0,
        "particle_mm": particle * 1000.0,
        "porosity": eps,
        "mass_sorbent_g": mass_sorbent * 1000.0,
        "superficial_velocity_m_s": u_s,
        "interstitial_velocity_m_s": u_s / eps,
        "u_mf_m_s": u_mf,
        "u_ratio": u_ratio,
        "pressure_drop_pa": dp_ergun,
        "inlet_pressure_bar": pressure_pa / 1e5,
        "pressure_drop_pct": 100.0 * dp_ergun / pressure_pa,
        "feed_co2_pct": y_feed * 100.0,
        "flow_ml_min": flow * 60.0 * 1e6,
        "temperature_c": float(temperature_c),
        "q_eq_mmol_g": q_eq,
        "q_bt_mmol_g": float(q_bt),
        "utilisation": float(q_bt / q_eq) if q_eq > 0 else float("nan"),
        "stoich_time_min": stoich_s / 60.0,
        "breakthrough_min": t_bt / 60.0,
        "saturation_min": t_sat / 60.0,
        "reached_breakthrough": bool(reached_bt),
        "reached_saturation": bool(reached_sat),
        "co2_per_cycle_g": co2_g,
        "dry_ice_per_cycle_kg": dry_ice_kg,
        "mass_balance_pct": mass_balance_pct,
        "co2_fed_mol": fed_mol,
        "co2_out_mol": out_mol,
        "regen_energy_kj": regen_kj,
        "capture_energy_kj_kg": capture_kj_kg,
        "dry_ice_energy_kj_kg": dry_ice_kj_kg,
        "total_energy_kj_kg": total_kj_kg,
        "regen_temp_c": float(regen_temp_c),
        "heat_recovery_pct": float(heat_recovery_pct),
        "dry_ice_kwh_kg": float(dry_ice_kwh_kg),
        "heat_of_adsorption_kj_mol": float(heat_of_adsorption_kj_mol),
        "simulated_minutes": float(times[-1] / 60.0),
        "n_cells": n_cells,
    }

    return {
        "t_min": times / 60.0,
        "c_out": c_out,
        "q_mean": q_mean,
        "q_profiles": q_profiles,
        "c_profiles": c_profiles,
        "z_cm": z * 100.0,
        "metrics": metrics,
    }


def column_figure(data, theme_name, snapshot_index=None):
    p = palette(theme_name)
    metrics = data["metrics"]
    profiles = data["q_profiles"]
    if snapshot_index is None:
        snapshot_index = len(profiles) - 1
    snapshot_index = int(np.clip(snapshot_index, 0, len(profiles) - 1))
    q_profile = profiles[snapshot_index]
    c_profile = data["c_profiles"][snapshot_index]
    z_cm = data["z_cm"]
    radius_cm = metrics["bed_diameter_cm"] / 2.0

    theta = np.linspace(0.0, 2.0 * math.pi, 49)
    x = radius_cm * np.cos(theta)[None, :] * np.ones((len(z_cm), 1))
    y = radius_cm * np.sin(theta)[None, :] * np.ones((len(z_cm), 1))
    z = np.tile(z_cm[:, None], (1, len(theta)))
    color = np.tile(q_profile[:, None], (1, len(theta)))

    figure = go.Figure()
    figure.add_trace(
        go.Surface(
            x=x,
            y=y,
            z=z,
            surfacecolor=color,
            colorscale=capacity_scale(theme_name),
            cmin=0.0,
            cmax=max(float(metrics["q_eq_mmol_g"]), 0.01),
            colorbar=dict(
                title=dict(text="Loading (mmol/g)", side="right", font=dict(size=10, color=p["muted"])),
                tickfont=dict(size=9, color=p["muted"]),
                len=0.66,
                thickness=12,
                outlinewidth=0,
            ),
            lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2, roughness=0.55),
            hovertemplate=(
                "Bed height: %{z:.1f} cm<br>"
                "Loading: %{surfacecolor:.2f} mmol/g<extra></extra>"
            ),
            name="Adsorbent loading",
        )
    )

    # Adsorption front: interpolate the axial position where C/C0 reaches 0.05.
    front_cm = None
    above = np.where(c_profile >= 0.05)[0]
    if len(above):
        index = int(above[0])
        if index == 0:
            front_cm = float(z_cm[0])
        else:
            c0, c1 = c_profile[index - 1], c_profile[index]
            fraction = (0.05 - c0) / max(c1 - c0, 1e-12)
            front_cm = float(z_cm[index - 1] + fraction * (z_cm[index] - z_cm[index - 1]))
    if front_cm is not None:
        ring_x = radius_cm * np.cos(theta) * 1.01
        ring_y = radius_cm * np.sin(theta) * 1.01
        figure.add_trace(
            go.Scatter3d(
                x=ring_x,
                y=ring_y,
                z=np.full_like(ring_x, front_cm),
                mode="lines",
                line=dict(color=p["accent"], width=6),
                hovertemplate=f"Adsorption front: {front_cm:.1f} cm<extra></extra>",
                name="5% breakthrough front",
            )
        )

    layout = _base_layout(p, height=540)
    layout.update(
        scene=_scene(
            p,
            "x (cm)",
            "y (cm)",
            "Bed height (cm)",
            aspect=dict(x=1.0, y=1.0, z=2.4),
            camera=dict(x=1.5, y=1.5, z=0.95),
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    figure.update_layout(**layout)
    return figure


def breakthrough_surface_figure(data, theme_name):
    p = palette(theme_name)
    figure = go.Figure(
        go.Surface(
            x=data["t_min"],
            y=data["z_cm"],
            z=data["c_profiles"].T,
            colorscale=[
                [0.0, "#0B2E59"],
                [0.35, "#2E9BD6"],
                [0.65, "#5AC8FA"],
                [0.85, "#F2B84B"],
                [1.0, "#C46A00"],
            ],
            cmin=0.0,
            cmax=1.0,
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor=p["muted"],
                    project=dict(z=True),
                )
            ),
            colorbar=dict(
                title=dict(text="C/C₀", side="right", font=dict(size=10, color=p["muted"])),
                tickfont=dict(size=9, color=p["muted"]),
                len=0.66,
                thickness=12,
                outlinewidth=0,
            ),
            hovertemplate=(
                "Time: %{x:.1f} min<br>Bed height: %{y:.1f} cm"
                "<br>C/C₀: %{z:.2f}<extra></extra>"
            ),
        )
    )
    layout = _base_layout(p, height=520)
    layout.update(
        scene=_scene(p, "Time (min)", "Bed height (cm)", "C/C₀"),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    figure.update_layout(**layout)
    return figure


def breakthrough_curve_figure(data, theme_name):
    p = palette(theme_name)
    metrics = data["metrics"]
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=data["t_min"],
            y=data["c_out"],
            mode="lines",
            line=dict(color=p["accent"], width=2.4),
            fill="tozeroy",
            fillcolor="rgba(0,102,204,0.10)" if theme_name != "dark" else "rgba(41,151,255,0.14)",
            name="Outlet C/C₀",
            hovertemplate="%{x:.1f} min<br>C/C₀ = %{y:.3f}<extra></extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=data["t_min"],
            y=data["q_mean"] / max(metrics["q_eq_mmol_g"], 1e-9),
            mode="lines",
            line=dict(color=p["warn"], width=1.8, dash="dot"),
            name="Mean loading / q_eq",
            hovertemplate="%{x:.1f} min<br>q/q_eq = %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    figure.add_hline(
        y=0.05,
        line=dict(color=p["muted"], width=1, dash="dash"),
        annotation_text="5% breakthrough",
        annotation_position="bottom right",
        annotation_font=dict(size=9, color=p["muted"]),
    )
    figure.add_vline(
        x=metrics["breakthrough_min"],
        line=dict(color=p["accent"], width=1.2, dash="dash"),
    )
    layout = _base_layout(p, height=390)
    layout.update(
        margin=dict(l=0, r=0, t=28, b=0),
        xaxis_title="Time (min)",
        yaxis_title="Outlet C/C₀",
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=9, color=p["ink_soft"])),
    )
    figure.update_layout(**layout)
    figure.update_yaxes(title_text="q / q_eq", secondary_y=True, range=[0, 1.08])
    figure.update_yaxes(range=[0, 1.08], secondary_y=False)
    _style_2d(figure, p)
    return figure


# ---------------------------------------------------------------------------
# Regeneration control simulation
# ---------------------------------------------------------------------------
def regeneration_simulation(
    q0_mmol_g=2.0,
    mass_kg=0.02,
    cp_kj_kgk=1.0,
    t_initial_c=35.0,
    t_set_c=100.0,
    t_ambient_c=25.0,
    ua_w_k=2.5,
    heater_max_w=350.0,
    heat_of_adsorption_kj_mol=70.0,
    k_ref_s=0.004,
    ea_kj_mol=60.0,
    purge_n2_ml_min=0.0,
    kp=6.0,
    ki=0.05,
    kd=20.0,
    open_loop_power_w=180.0,
    disturbance=False,
    duration_min=60.0,
    dt_s=1.0,
):
    """Compare PID and constant-power regeneration of a lumped sorbent bed.

    The bed is heated by a cartridge/heater jacket. The controller manipulates
    heater power to follow a regeneration temperature setpoint. Desorption is
    endothermic and follows an Arrhenius LDF rate toward a temperature-dependent
    equilibrium loading. The model is deliberately lumped; it is a control
    demonstration, not a heat-transfer design.
    """
    q0 = max(float(q0_mmol_g), 0.01)
    mass = max(float(mass_kg), 1e-5)
    cp = max(float(cp_kj_kgk), 0.1) * 1000.0  # J kg-1 K-1
    thermal_mass = 1.35 * mass * cp  # include a modest column/hardware mass
    t0 = float(t_initial_c) + 273.15
    t_set = float(t_set_c) + 273.15
    t_amb = float(t_ambient_c) + 273.15
    ua = max(float(ua_w_k), 0.0)
    p_max = max(float(heater_max_w), 1.0)
    d_h = max(float(heat_of_adsorption_kj_mol), 1.0) * 1000.0
    ea = max(float(ea_kj_mol), 1.0) * 1000.0
    k_ref = max(float(k_ref_s), 1e-8)
    t_ref = 373.15
    n2_mol_s = max(float(purge_n2_ml_min), 0.0) * 1e-6 / 60.0 / 0.022414
    kp = max(float(kp), 0.0)
    ki = max(float(ki), 0.0)
    kd = max(float(kd), 0.0)
    duration = max(float(duration_min), 1.0) * 60.0
    dt = max(float(dt_s), 0.2)
    steps = int(math.ceil(duration / dt))
    n0 = q0 * mass  # mol

    def run(power_mode):
        temperature = t0
        loading = q0
        integral = 0.0
        derivative_filter = 0.0
        previous_temperature = t0
        desorbed = 0.0
        energy = 0.0
        purity_weighted = 0.0
        purity_time = 0.0
        settle_time = float("nan")
        overshoot = 0.0
        power = 0.0
        history = {
            "t": [],
            "temperature": [],
            "power": [],
            "loading": [],
            "purity": [],
            "desorbed": [],
        }
        for step in range(steps + 1):
            time_s = step * dt
            if step % max(1, steps // 240) == 0 or step == steps:
                purity = 0.0
                history["t"].append(time_s / 60.0)
                history["temperature"].append(temperature - 273.15)
                history["power"].append(power)
                history["loading"].append(loading / q0)
                history["desorbed"].append(desorbed / n0 * 100.0 if n0 > 0 else 0.0)
                history["purity"].append(history.get("last_purity", 0.0))

            if step == steps:
                break

            error = t_set - temperature
            derivative = (temperature - previous_temperature) / dt
            derivative_filter = 0.85 * derivative_filter + 0.15 * derivative
            previous_temperature = temperature

            if power_mode == "pid":
                power = kp * error + ki * integral - kd * derivative_filter
                power = float(np.clip(power, 0.0, p_max))
                saturated_high = power >= p_max - 1e-9 and error > 0
                saturated_low = power <= 1e-9 and error < 0
                if not (saturated_high or saturated_low):
                    integral += error * dt
                    integral = float(np.clip(integral, -1e6, 1e6))
            else:
                power = float(np.clip(open_loop_power_w, 0.0, p_max))

            if disturbance and time_s >= 15.0 * 60.0:
                effective_ua = ua * 1.8
            else:
                effective_ua = ua

            q_eq = q0 * math.exp(-(d_h / R_GAS) * (1.0 / t0 - 1.0 / temperature))
            q_eq = float(np.clip(q_eq, 0.0, q0))
            k_rate = k_ref * math.exp(-(ea / R_GAS) * (1.0 / temperature - 1.0 / t_ref))
            dqdt = -k_rate * max(loading - q_eq, 0.0)
            loading = max(loading + dqdt * dt, 0.0)

            desorption_heat = d_h * max(-dqdt, 0.0) * mass
            temperature += dt * (
                power - effective_ua * (temperature - t_amb) - desorption_heat
            ) / thermal_mass
            temperature = max(temperature, 200.0)

            co2_rate = max(-dqdt, 0.0) * mass
            purity = co2_rate / (co2_rate + n2_mol_s) if (co2_rate + n2_mol_s) > 0 else 0.0
            history["last_purity"] = purity
            if purity > 0:
                purity_weighted += purity * co2_rate * dt
                purity_time += co2_rate * dt
            desorbed += co2_rate * dt
            energy += power * dt

            if np.isnan(settle_time) and abs(temperature - t_set) <= 2.0 and time_s > 30:
                settle_time = time_s / 60.0
            overshoot = max(overshoot, temperature - t_set)

        return {
            "t": np.asarray(history["t"]),
            "temperature": np.asarray(history["temperature"]),
            "power": np.asarray(history["power"]),
            "loading": np.asarray(history["loading"]),
            "purity": np.asarray(history["purity"]),
            "desorbed_pct": np.asarray(history["desorbed"]),
            "settling_min": settle_time,
            "overshoot_c": max(overshoot, 0.0) * 1.0,
            "energy_kwh": energy / 3.6e6,
            "desorbed_pct_final": desorbed / n0 * 100.0 if n0 > 0 else 0.0,
            "avg_purity": (purity_weighted / purity_time) if purity_time > 0 else 0.0,
        }

    pid = run("pid")
    open_loop = run("open_loop")
    return {
        "pid": pid,
        "open_loop": open_loop,
        "setpoint_c": float(t_set_c),
        "params": {
            "q0_mmol_g": q0,
            "mass_kg": mass,
            "t_initial_c": float(t_initial_c),
            "t_set_c": float(t_set_c),
            "ua_w_k": ua,
            "heater_max_w": p_max,
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "open_loop_power_w": float(open_loop_power_w),
            "purge_n2_ml_min": float(purge_n2_ml_min),
            "disturbance": bool(disturbance),
            "duration_min": float(duration_min),
        },
    }


def control_figure(data, theme_name):
    p = palette(theme_name)
    pid = data["pid"]
    open_loop = data["open_loop"]
    setpoint = data["setpoint_c"]

    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Bed temperature",
            "Heater power",
            "Fraction of initial loading",
            "Off-gas CO₂ purity",
        ),
        horizontal_spacing=0.10,
        vertical_spacing=0.22,
    )
    figure.add_trace(
        go.Scatter(
            x=pid["t"],
            y=pid["temperature"],
            mode="lines",
            line=dict(color=p["accent"], width=2.3),
            name="PID temperature",
            hovertemplate="%{x:.1f} min<br>%{y:.1f} °C<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=open_loop["t"],
            y=open_loop["temperature"],
            mode="lines",
            line=dict(color=p["warn"], width=1.7, dash="dot"),
            name="Open-loop temperature",
            hovertemplate="%{x:.1f} min<br>%{y:.1f} °C<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_hline(
        y=setpoint,
        line=dict(color=p["muted"], width=1, dash="dash"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=pid["t"],
            y=pid["power"],
            mode="lines",
            line=dict(color=p["accent2"], width=2.0),
            name="PID power",
            hovertemplate="%{x:.1f} min<br>%{y:.0f} W<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=open_loop["t"],
            y=open_loop["power"],
            mode="lines",
            line=dict(color=p["warn"], width=1.5, dash="dot"),
            name="Open-loop power",
            hovertemplate="%{x:.1f} min<br>%{y:.0f} W<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=pid["t"],
            y=pid["loading"],
            mode="lines",
            line=dict(color=p["good"], width=2.2),
            name="PID loading",
            hovertemplate="%{x:.1f} min<br>q/q₀ = %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=open_loop["t"],
            y=open_loop["loading"],
            mode="lines",
            line=dict(color=p["warn"], width=1.5, dash="dot"),
            name="Open-loop loading",
            hovertemplate="%{x:.1f} min<br>q/q₀ = %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=pid["t"],
            y=pid["purity"] * 100.0,
            mode="lines",
            line=dict(color=p["accent"], width=2.0),
            name="PID purity",
            hovertemplate="%{x:.1f} min<br>%{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=open_loop["t"],
            y=open_loop["purity"] * 100.0,
            mode="lines",
            line=dict(color=p["warn"], width=1.5, dash="dot"),
            name="Open-loop purity",
            hovertemplate="%{x:.1f} min<br>%{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=2,
    )
    layout = _base_layout(p, height=620)
    layout.update(
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=9, color=p["ink_soft"])),
    )
    figure.update_layout(**layout)
    _style_2d(figure, p)
    for annotation in figure.layout.annotations:
        annotation.font = dict(size=11, color=p["ink_soft"])
    return figure


def control_phase_figure(data, theme_name):
    p = palette(theme_name)
    pid = data["pid"]
    open_loop = data["open_loop"]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter3d(
            x=pid["temperature"],
            y=pid["loading"],
            z=pid["power"],
            mode="lines",
            line=dict(
                color=pid["t"],
                colorscale=capacity_scale(theme_name),
                width=5,
            ),
            hovertemplate=(
                "T = %{x:.1f} °C<br>q/q₀ = %{y:.3f}<br>P = %{z:.0f} W<extra></extra>"
            ),
            name="PID trajectory",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=open_loop["temperature"],
            y=open_loop["loading"],
            z=open_loop["power"],
            mode="lines",
            line=dict(color=p["warn"], width=2, dash="dot"),
            hovertemplate=(
                "T = %{x:.1f} °C<br>q/q₀ = %{y:.3f}<br>P = %{z:.0f} W<extra></extra>"
            ),
            name="Open-loop trajectory",
        )
    )
    layout = _base_layout(p, height=500)
    layout.update(
        scene=_scene(p, "Temperature (°C)", "q / q₀", "Heater power (W)"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    figure.update_layout(**layout)
    return figure


# ---------------------------------------------------------------------------
# Small helpers used by the UI
# ---------------------------------------------------------------------------
def simulation_csv(data):
    """Return a tidy breakthrough CSV for download."""
    frame = pd.DataFrame(
        {
            "time_min": data["t_min"],
            "outlet_c_over_c0": data["c_out"],
            "mean_loading_mmol_g": data["q_mean"],
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


def control_csv(data):
    """Return a tidy control CSV for download."""
    pid = data["pid"]
    open_loop = data["open_loop"]
    length = min(len(pid["t"]), len(open_loop["t"]))
    frame = pd.DataFrame(
        {
            "time_min": pid["t"][:length],
            "pid_temperature_c": pid["temperature"][:length],
            "open_loop_temperature_c": open_loop["temperature"][:length],
            "pid_power_w": pid["power"][:length],
            "open_loop_power_w": open_loop["power"][:length],
            "pid_loading_fraction": pid["loading"][:length],
            "open_loop_loading_fraction": open_loop["loading"][:length],
            "pid_purity_fraction": pid["purity"][:length],
            "open_loop_purity_fraction": open_loop["purity"][:length],
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


def surface_csv(data):
    """Return the response-surface grid as a CSV."""
    xx, yy = np.meshgrid(data["x"], data["y"])
    frame = pd.DataFrame(
        {
            data["x_feature"]: xx.ravel(),
            data["y_feature"]: yy.ravel(),
            "predicted_capacity_mmol_g": data["z"].ravel(),
        }
    )
    return frame.to_csv(index=False).encode("utf-8")
