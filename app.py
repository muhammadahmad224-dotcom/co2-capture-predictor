"""
CO2 Capture Capacity Predictor — Streamlit GUI
================================================
Front-end for the trained model produced by co2_capture_ml_pipeline.py.

Run from the project folder:
    streamlit run app.py

The pipeline script is treated as the backend and is never modified. The app
loads its saved artefacts:
    outputs/best_model.joblib
    outputs/model_metadata.json
    outputs/feature_importance.csv
    outputs/model_comparison.csv
    outputs/plots/*.png
    outputs/logs/training_log.txt

The local build (app_local.py) can also replace dataset.csv from the Backend
tab and retrain the pipeline in place.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import viz3d  # type: ignore
    VIZ3D_IMPORT_ERROR = None
except Exception as _viz3d_exc:  # pragma: no cover - depends on environment
    viz3d = None  # type: ignore
    VIZ3D_IMPORT_ERROR = _viz3d_exc

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
LOG_DIR = OUTPUT_DIR / "logs"
LOG_PATH = LOG_DIR / "training_log.txt"

MODEL_PATH = OUTPUT_DIR / "best_model.joblib"
META_PATH = OUTPUT_DIR / "model_metadata.json"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
COMPARISON_PATH = OUTPUT_DIR / "model_comparison.csv"
DATASET_PATH = BASE_DIR / "dataset.csv"
FALLBACK_DATASET = BASE_DIR.parent / "Data set for ML proj" / "dataset.xlsx"

DATA_DIR = BASE_DIR / "data"
BACKUP_DIR = DATA_DIR / "backups"
UPLOAD_DIR = DATA_DIR / "uploads"
ORIGINAL_DATASET_PATH = DATA_DIR / "dataset_original.csv"

TARGET = "CO2 Capacity (mmol/g)"
try:
    APP_VERSION = (BASE_DIR / "VERSION").read_text(encoding="utf-8").strip() or "1.0.0"
except OSError:
    APP_VERSION = "1.0.0"
CATEGORICAL_COLUMNS = {
    "Support",
    "Amine 1 or Additive 1",
    "Amine 2 or Additve 2",
    "Addtive 3",
    "1°, 2°, 3° Amine Ratio",
    "DOI",
}

RAW_COLUMNS = [
    "Support",
    "Amine 1 or Additive 1",
    "1°, 2°, 3° Amine Ratio",
    "MW or Mn (g/mol)",
    "Organic Content on Adsorbent Basis (%)",
    "N Content on Adsorbent Basis (mmol/g)",
    "Amine 2 or Additve 2",
    "Addtive 3",
    "Amine 2 or Additive 2  to Amine 1 Ratio",
    "Additive 3 to Amine 1 Ratio",
    "OH to N ratio",
    "BET Surface Area of Solid Support (m2g-1)",
    "Pore Volume of Solid Support (cm3g-1)",
    "Average Pore Diameters (nm)",
    "Relative Humidity (%)",
    "CO2 Concentration (vol%)",
    "Flow Rate (mL/min)",
    "Adsorption Time (min)",
    "Adsorption Temperature (℃)",
    TARGET,
    "Amine Efficiency (mmol/mmol)",
    "Time to Half Saturation (min)",
    "Time to 90% Saturation (min)",
    "Desorption Temperature (℃)",
    "Weight Loss Stability (%)",
    "Capacity Loss Stability (%)",
    "Cycle Number",
    "Heat of Adsorption (kJ/mmol)",
    "DOI",
]
REQUIRED_RAW_COLUMNS = RAW_COLUMNS[:20]

INK = "#1D1D1F"
INK_SOFT = "#424245"
MUTED = "#6E6E73"
RULE = "#D2D2D7"
RUST = "#0066CC"
PINE = "#1F7A33"
SAND = "#D2D2D7"
PAPER = "#F5F5F7"
CARD = "#FBFBFD"
GRID = "#D2D2D7"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Display", "SF Pro Text", "Helvetica Neue", "Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK_SOFT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "axes.titlecolor": INK,
    }
)

SLIDER_SPECS = {
    "Organic Content on Adsorbent Basis (%)": (2.5, 135.0, 0.5),
    "N Content on Adsorbent Basis (mmol/g)": (0.0, 90.0, 0.1),
    "BET Surface Area of Solid Support (m2g-1)": (120.0, 3500.0, 10.0),
    "Pore Volume of Solid Support (cm3g-1)": (0.25, 8.5, 0.01),
    "Average Pore Diameters (nm)": (1.0, 70.0, 0.1),
    "Relative Humidity (%)": (0.0, 100.0, 1.0),
    "CO2 Concentration (vol%)": (0.02, 100.0, 0.1),
    "Flow Rate (mL/min)": (20.0, 300.0, 5.0),
    "Adsorption Time (min)": (15.0, 1440.0, 5.0),
    "Adsorption Temperature (℃)": (-30.0, 200.0, 1.0),
}

SENSITIVITY_FEATURES = [
    "Organic Content on Adsorbent Basis (%)",
    "N Content on Adsorbent Basis (mmol/g)",
    "BET Surface Area of Solid Support (m2g-1)",
    "Pore Volume of Solid Support (cm3g-1)",
    "Average Pore Diameters (nm)",
    "CO2 Concentration (vol%)",
    "Adsorption Temperature (℃)",
    "Relative Humidity (%)",
    "Flow Rate (mL/min)",
    "Adsorption Time (min)",
    "MW or Mn (g/mol)",
]

FONT_CSS_PATH = BASE_DIR / "static" / "fonts" / "fonts.css"
try:
    FONT_CSS = FONT_CSS_PATH.read_text(encoding="utf-8")
except OSError:
    # Fonts are optional: the system fallbacks below keep the app usable.
    FONT_CSS = ""

LIGHT_THEME = {
    "bg": "#F5F5F7",
    "card": "#FBFBFD",
    "oat": "#ECECF0",
    "sidebar": "rgba(251,251,253,.82)",
    "ink": "#1D1D1F",
    "ink_soft": "#424245",
    "muted": "#6E6E73",
    "rule": "rgba(0,0,0,.10)",
    "primary": "#0066CC",
    "primary_hover": "#0071E3",
    "secondary": "#6E6E73",
    "accent": "#0066CC",
    "accent_ink": "#0057B8",
    "success": "#1F7A33",
    "warning": "#9A4E00",
    "error": "#C40012",
    "on_primary": "#F5F5F7",
    "cta_top": "#0868CC",
    "cta_bottom": "#005FBF",
    "cta_top_hover": "#0A5FB8",
    "cta_bottom_hover": "#0057B3",
    "clay": "#C7C7CC",
    "sage": "#5AC8FA",
    "grid": "#D2D2D7",
    "tape_1": "#FBFBFD",
    "tape_2": "#E5E5EA",
    "ink_rgb": "29,29,31",
    "accent_rgb": "0,102,204",
    "warning_rgb": "154,78,0",
    "surface_rgb": "251,251,253",
    "sage_rgb": "90,200,250",
    "shadow": "rgba(0,0,0,.22)",
    "shadow_soft": "rgba(0,0,0,.05)",
    "shadow_inset": "rgba(0,0,0,.10)",
    "hairline": "rgba(0,0,0,.08)",
    "tick": "rgba(0,0,0,.08)",
    "q": "rgba(0,0,0,.25)",
    "track_border": "rgba(0,0,0,.08)",
    "plot_paper": "#F5F5F7",
    "code_bg": "#F0F0F3",
    "input_bg": "#FBFBFD",
    "seg_active": "#FBFBFD",
    "glass": "linear-gradient(180deg, rgba(251,251,253,.90), rgba(251,251,253,.64))",
    "glass_border": "rgba(255,255,255,.88)",
    "glass_shadow": "0 28px 70px -34px rgba(0,0,0,.30)",
    "sheen": "inset 0 1px 0 rgba(255,255,255,.95)",
    "glow_1": "rgba(0,113,227,.20)",
    "glow_2": "rgba(191,90,242,.15)",
    "glow_3": "rgba(255,45,85,.10)",
    "header_bg": "rgba(245,245,247,.72)",
    "sheen_overlay": "rgba(255,255,255,.55)",
    "track_highlight": "rgba(255,255,255,.55)",
}

DARK_THEME = {
    "bg": "#0A0A0C",
    "card": "#1C1C1E",
    "oat": "#2C2C2E",
    "sidebar": "rgba(22,22,24,.82)",
    "ink": "#F5F5F7",
    "ink_soft": "#D1D1D6",
    "muted": "#A1A1A6",
    "rule": "rgba(255,255,255,.12)",
    "primary": "#2997FF",
    "primary_hover": "#4AA9FF",
    "secondary": "#8E8E93",
    "accent": "#2997FF",
    "accent_ink": "#4AA9FF",
    "success": "#30D158",
    "warning": "#FF9F0A",
    "error": "#FF453A",
    "on_primary": "#0A0A0C",
    "cta_top": "#3AA3FF",
    "cta_bottom": "#2997FF",
    "cta_top_hover": "#55B0FF",
    "cta_bottom_hover": "#4AA9FF",
    "clay": "#3A3A3C",
    "sage": "#64D2FF",
    "grid": "#3A3A3C",
    "tape_1": "#2C2C2E",
    "tape_2": "#1C1C1E",
    "ink_rgb": "245,245,247",
    "accent_rgb": "41,151,255",
    "warning_rgb": "255,159,10",
    "surface_rgb": "28,28,30",
    "sage_rgb": "100,210,255",
    "shadow": "rgba(0,0,0,.55)",
    "shadow_soft": "rgba(0,0,0,.35)",
    "shadow_inset": "rgba(0,0,0,.55)",
    "hairline": "rgba(255,255,255,.10)",
    "tick": "rgba(255,255,255,.10)",
    "q": "rgba(255,255,255,.30)",
    "track_border": "rgba(255,255,255,.14)",
    "plot_paper": "#F5F5F7",
    "code_bg": "#141416",
    "input_bg": "#1C1C1E",
    "seg_active": "#3A3A3C",
    "glass": "linear-gradient(180deg, rgba(255,255,255,.11), rgba(255,255,255,.04))",
    "glass_border": "rgba(255,255,255,.14)",
    "glass_shadow": "0 28px 70px -34px rgba(0,0,0,.85)",
    "sheen": "inset 0 1px 0 rgba(255,255,255,.14)",
    "glow_1": "rgba(41,151,255,.30)",
    "glow_2": "rgba(191,90,242,.24)",
    "glow_3": "rgba(255,55,95,.16)",
    "header_bg": "rgba(10,10,12,.72)",
    "sheen_overlay": "rgba(255,255,255,.08)",
    "track_highlight": "rgba(255,255,255,.08)",
}


def build_css(theme_name):
    """Return the full stylesheet for the selected theme."""
    palette = DARK_THEME if theme_name == "dark" else LIGHT_THEME
    theme_vars = "\n".join(
        f"    --{key.replace('_', '-')}: {value};"
        for key, value in palette.items()
    )
    css = CSS_TEMPLATE.replace("__THEME_VARS__", theme_vars)
    extra = WIDGET_CSS + STUDIO_CSS + (DARK_CSS if theme_name == "dark" else "")
    return css.replace("</style>", extra + "</style>")


def apply_matplotlib_theme(theme_name):
    """Keep charts in step with the selected interface theme."""
    palette = DARK_THEME if theme_name == "dark" else LIGHT_THEME
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "SF Pro Display",
                "SF Pro Text",
                "Helvetica Neue",
                "Segoe UI",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.edgecolor": palette["grid"],
            "axes.labelcolor": palette["ink_soft"],
            "xtick.color": palette["muted"],
            "ytick.color": palette["muted"],
            "text.color": palette["ink"],
            "figure.facecolor": palette["bg"],
            "axes.facecolor": palette["bg"],
            "axes.titlecolor": palette["ink"],
        }
    )
    global INK, INK_SOFT, MUTED, RULE, RUST, PINE, SAND, PAPER, CARD, GRID
    INK = palette["ink"]
    INK_SOFT = palette["ink_soft"]
    MUTED = palette["muted"]
    RULE = palette["grid"]
    RUST = palette["primary"]
    PINE = palette["success"]
    SAND = palette["grid"]
    PAPER = palette["bg"]
    CARD = palette["card"]
    GRID = palette["grid"]


WIDGET_CSS = """
/* Streamlit widgets follow the selected theme tokens. */
div[data-baseweb="select"] input {color: var(--ink) !important;}
div[data-baseweb="select"] svg {fill: var(--muted);}
div[data-baseweb="select"] > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] div {
    color: var(--ink) !important;
    background: var(--input-bg) !important;
    border-color: var(--rule) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stMultiSelect"] div[data-baseweb="select"] span {color: var(--ink) !important;}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] ul,
[data-baseweb="popover"] li {
    background: var(--card) !important;
    color: var(--ink) !important;
    border-color: var(--rule) !important;
}
[role="option"] {color: var(--ink) !important;}
[role="option"]:hover, [role="option"][aria-selected="true"] {
    background: var(--oat) !important;
    color: var(--ink) !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background: var(--input-bg) !important;
    color: var(--ink) !important;
    border-color: var(--rule) !important;
}
[data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] div[data-baseweb="base-input"],
[data-testid="stNumberInput"] div[data-baseweb="input"] > div,
[data-testid="stNumberInputContainer"] > div,
[data-testid="stNumberInputContainer"] > div > div,
[data-testid="stTextInput"] div[data-baseweb="input"],
[data-testid="stTextInput"] div[data-baseweb="input"] > div,
[data-testid="stTextArea"] div[data-baseweb="textarea"],
[data-testid="stTextArea"] div[data-baseweb="textarea"] > div {
    background: var(--input-bg) !important;
    border-color: var(--rule) !important;
    color: var(--ink) !important;
    transition: none !important;
}
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span {color: var(--ink) !important;}
[data-testid="stTooltipIcon"],
[data-testid="stTooltipIcon"] svg {
    color: var(--muted) !important;
    fill: var(--muted) !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"] {
    color: var(--muted) !important;
    fill: var(--muted) !important;
}
[data-testid="stHeaderActionElements"] a,
[data-testid="stHeaderActionElements"] svg {
    color: var(--accent-ink) !important;
    stroke: var(--accent-ink) !important;
}
[data-testid="stToast"] {
    background: var(--card) !important;
    color: var(--ink) !important;
    border: 1px solid var(--rule) !important;
}
[data-testid="stToast"] * {color: var(--ink) !important;}
[data-testid="stStatusWidget"] {
    background: var(--card) !important;
    color: var(--ink) !important;
    border-color: var(--rule) !important;
}
[data-testid="stStatusWidget"] p,
[data-testid="stStatusWidget"] span,
[data-testid="stStatusWidget"] div {color: var(--ink) !important;}
[data-testid="stSpinner"], [data-testid="stSpinner"] * {color: var(--ink) !important;}
[data-testid="stException"] {background: var(--card) !important; color: var(--ink) !important;}
input::placeholder,
textarea::placeholder {color: var(--muted) !important; opacity: 1 !important;}
[data-testid="stNumberInput"] button {
    background: var(--input-bg) !important;
    color: var(--ink) !important;
    border-color: var(--rule) !important;
}
[data-testid="stNumberInput"] button svg {fill: var(--ink);}
[data-testid="stExpander"] details {
    background: var(--glass) !important;
    border-color: var(--glass-border) !important;
    color: var(--ink);
}
[data-testid="stExpander"] details summary {
    background: transparent !important;
    color: var(--ink) !important;
}
[data-testid="stExpander"] details summary p,
[data-testid="stExpander"] details summary span {color: var(--ink) !important;}
[data-testid="stExpander"] details summary svg {fill: var(--muted) !important;}
[data-testid="stExpander"] details summary [data-testid="stIconMaterial"] {color: var(--muted) !important;}
[data-testid="stDataFrame"] {
    background: var(--plot-paper);
    border-color: var(--rule);
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(var(--surface-rgb), .45) !important;
    border-color: var(--rule) !important;
    color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] small {color: var(--ink) !important;}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--input-bg) !important;
    color: var(--ink) !important;
    border-color: var(--rule) !important;
}
[data-testid="stAlert"] {
    background: var(--card) !important;
    color: var(--ink) !important;
    border-color: var(--glass-border) !important;
}
[data-testid="stAlert"] p {color: var(--ink);}
[data-testid="stCode"] pre, pre, code {
    background: var(--code-bg) !important;
    color: var(--ink) !important;
}
[data-testid="stCode"] pre {border:1px solid var(--rule); border-radius:16px;}
[data-testid="stCode"] code {background: transparent !important;}
[data-testid="stCode"] code span,
[data-testid="stCode"] pre span {color: var(--ink-soft) !important;}
[data-testid="stSlider"] {color: var(--ink);}
[data-testid="stSlider"] [role="slider"] {
    background: var(--primary) !important;
    border-color: var(--primary) !important;
    box-shadow: 0 2px 8px rgba(var(--accent-rgb), .35) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="progressbar"] {
    background: var(--primary) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background: var(--rule) !important;
}
[data-testid="stSlider"] [data-testid="stSliderTickBar"],
[data-testid="stSlider"] [data-testid="stSliderTickBar"] * {color: var(--muted) !important;}
[data-testid="stSliderThumbValue"] {color: var(--on-primary) !important;}
[data-testid="stDownloadButton"] > button,
.stButton > button {
    background: var(--glass) !important;
    color: var(--ink) !important;
    border-color: var(--glass-border) !important;
    box-shadow: 0 1px 2px var(--shadow-soft), var(--sheen) !important;
}
[data-testid="stDownloadButton"] > button:hover,
.stButton > button:hover {
    background: var(--card) !important;
    border-color: var(--clay) !important;
    color: var(--ink) !important;
    box-shadow: 0 10px 24px -12px var(--shadow), var(--sheen) !important;
}
[data-testid="stDownloadButton"] > button[kind="primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(180deg, var(--cta-top), var(--cta-bottom)) !important;
    border-color: transparent !important;
    color: var(--on-primary) !important;
    box-shadow: 0 10px 24px -10px rgba(var(--accent-rgb), .55), inset 0 1px 0 rgba(255,255,255,.35) !important;
}
[data-testid="stDownloadButton"] > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(180deg, var(--cta-top-hover), var(--cta-bottom-hover)) !important;
    border-color: transparent !important;
    color: var(--on-primary) !important;
}
.stButton > button[kind="primary"] p,
[data-testid="stDownloadButton"] > button[kind="primary"] p,
[data-testid="stBaseButton-primary"] p {color: var(--on-primary) !important;}
[data-testid="stImage"] img {
    background: var(--plot-paper);
    border-color: var(--rule);
}
[data-testid="stMetric"] {
    background: var(--card);
    border-color: var(--glass-border);
}
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricLabel"] {color: var(--ink);}
"""

DARK_CSS = """
/* Dim rooms need a little more separation between glass and canvas. */
[data-testid="stSidebar"] {
    background: rgba(17,17,19,.88);
    border-right-color: rgba(255,255,255,.09);
}
.masthead, .stat-strip, .guide, .result {border-color: rgba(255,255,255,.15);}
.stat-strip {background: linear-gradient(180deg, rgba(255,255,255,.10), rgba(255,255,255,.035));}
[data-testid="stVerticalBlockBorderWrapper"] {background: rgba(255,255,255,.035);}
div[data-baseweb="select"] > div {background: rgba(255,255,255,.05) !important;}
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {background: rgba(255,255,255,.05) !important;}
[data-testid="stCode"] pre {background: #0F0F11 !important;}
::selection {background: rgba(41,151,255,.32);}
"""

STUDIO_CSS = """
/* 3D visuals ----------------------------------------------------------- */
.studio-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: .5rem;
    margin: .35rem 0 1.05rem;
}
.studio-chip {
    display: flex;
    flex-direction: column;
    gap: .1rem;
    min-width: 6.4rem;
    padding: .5rem .72rem;
    border-radius: 14px;
    background: var(--card);
    border: 1px solid var(--glass-border);
    box-shadow: var(--sheen), 0 12px 26px -20px var(--shadow);
}
.studio-chip span {
    font-size: .59rem;
    letter-spacing: .09em;
    text-transform: uppercase;
    color: var(--muted);
}
.studio-chip strong {
    font-size: .86rem;
    font-weight: 650;
    color: var(--ink);
}
.studio-title {
    font-size: 1.14rem;
    font-weight: 700;
    letter-spacing: -.01em;
    color: var(--ink);
    margin: .25rem 0 .15rem;
}
.studio-sub {
    font-size: .82rem;
    line-height: 1.55;
    color: var(--ink-soft);
    max-width: 62rem;
    margin-bottom: .55rem;
}
.studio-minihead {
    font-family: var(--font-sans);
    font-size: .78rem;
    font-weight: 650;
    letter-spacing: .01em;
    color: var(--ink);
    margin: .9rem 0 .4rem;
}
.studio-minihead span {
    font-weight: 450;
    color: var(--muted);
}
.studio-callout {
    font-size: .78rem;
    line-height: 1.5;
    color: var(--ink-soft);
    border-left: 3px solid var(--accent);
    background: rgba(var(--accent-rgb), .07);
    border-radius: 0 12px 12px 0;
    padding: .6rem .85rem;
    margin: .35rem 0 .9rem;
    max-width: 62rem;
}
.studio-footnote {
    font-size: .7rem;
    line-height: 1.5;
    color: var(--muted);
    border-top: 1px solid var(--rule);
    margin-top: 1.05rem;
    padding-top: .6rem;
    max-width: 62rem;
}
[data-testid="stPlotlyChart"] {
    background: var(--card);
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: .3rem;
    box-shadow: var(--sheen), 0 20px 44px -32px var(--shadow);
    overflow: hidden;
}
.js-plotly-plot .plotly .modebar {background: transparent !important;}
.js-plotly-plot .plotly .modebar-btn path {fill: var(--muted) !important;}
.js-plotly-plot .plotly .modebar-btn:hover path,
.js-plotly-plot .plotly .modebar-btn.active path {fill: var(--accent) !important;}
button[kind="segmented_control"] {
    border-color: var(--track-border) !important;
    color: var(--ink-soft) !important;
    background: transparent !important;
}
button[kind="segmented_control"] p {color: var(--ink-soft) !important;}
button[kind="segmented_control"]:hover {
    background: rgba(var(--accent-rgb), .08) !important;
    border-color: var(--track-border) !important;
}
button[kind="segmented_controlActive"] {
    background: var(--seg-active) !important;
    border-color: var(--accent) !important;
    box-shadow: var(--sheen);
}
button[kind="segmented_controlActive"] p {
    color: var(--accent-ink) !important;
    font-weight: 650;
}
"""

CSS_TEMPLATE = """
<style>
:root {
__THEME_VARS__
    --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
        "Segoe UI", Roboto, "Helvetica Neue", "Epilogue", Arial, sans-serif;
    --font-display: var(--font-sans);
}

html, body, [data-testid="stAppViewContainer"], [class*="st-"] {
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}
[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal;
    font-style: normal;
    line-height: 1;
    letter-spacing: normal;
}
[data-testid="stApp"] {
    color: var(--ink);
    background:
        radial-gradient(48% 36% at 8% 0%, var(--glow-1), transparent 70%),
        radial-gradient(40% 32% at 92% 4%, var(--glow-2), transparent 72%),
        radial-gradient(52% 40% at 72% 96%, var(--glow-3), transparent 74%),
        var(--bg);
    background-attachment: fixed;
}
[data-testid="stAppViewContainer"] {background: transparent; color: var(--ink);}
[data-testid="stHeader"] {background: transparent;}
::selection {background: rgba(var(--accent-rgb), .22);}
* {scrollbar-width: thin; scrollbar-color: rgba(var(--ink-rgb), .22) transparent;}
::-webkit-scrollbar {width: 12px; height: 12px;}
::-webkit-scrollbar-track {background: transparent;}
::-webkit-scrollbar-thumb {
    background: rgba(var(--ink-rgb), .18);
    border: 3px solid transparent;
    border-radius: 980px;
    background-clip: content-box;
}
::-webkit-scrollbar-thumb:hover {background: rgba(var(--ink-rgb), .30); background-clip: content-box;}
.block-container {padding-top: 2rem; padding-bottom: 3.2rem; max-width: 1200px;}

/* glass hero */
.masthead {
    position: relative;
    overflow: hidden;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 2.5rem;
    padding: 2rem 2.2rem 1.9rem;
    border-radius: 34px;
    border: 1px solid var(--glass-border);
    background: var(--glass);
    box-shadow: var(--glass-shadow), var(--sheen);
    backdrop-filter: blur(34px) saturate(180%);
    -webkit-backdrop-filter: blur(34px) saturate(180%);
}
.masthead::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(120% 90% at 12% -10%, var(--sheen-overlay), transparent 55%);
}
.masthead > * {position: relative; z-index: 1;}
.masthead h1 {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 3.55rem;
    line-height: 1.01;
    letter-spacing: -.045em;
    margin: .7rem 0 .7rem;
    color: var(--ink);
}
.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    padding: .3rem .7rem;
    border-radius: 980px;
    background: rgba(var(--accent-rgb), .10);
    border: 1px solid rgba(var(--accent-rgb), .16);
    color: var(--accent-ink);
    font-size: .64rem;
    font-weight: 650;
    letter-spacing: .07em;
    text-transform: uppercase;
}
.dek {max-width: 58ch; margin: 0; color: var(--ink-soft); font-size: 1rem; line-height: 1.6;}
.masthead-side {flex: 0 0 auto; text-align: right; padding-bottom: .25rem;}
.side-label {display: block; font-size: .72rem; font-weight: 500; color: var(--muted);}
.side-score {
    display: block;
    font-family: var(--font-display);
    font-size: 2.1rem;
    font-weight: 700;
    letter-spacing: -.04em;
    color: var(--ink);
    line-height: 1.15;
}
.side-sub {font-size: .75rem; color: var(--muted);}

/* metric strip */
.stat-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: var(--glass);
    border: 1px solid var(--glass-border);
    border-radius: 26px;
    padding: .55rem 1.1rem;
    margin: 1.4rem 0;
    box-shadow: var(--glass-shadow), var(--sheen);
    backdrop-filter: blur(26px) saturate(170%);
    -webkit-backdrop-filter: blur(26px) saturate(170%);
}
.stat-strip.three {grid-template-columns: repeat(3, 1fr);}
.stat {padding: .7rem 1.15rem; border-left: 1px solid var(--rule);}
.stat:first-child {border-left: 0; padding-left: .15rem;}
.stat-label {
    display: block;
    font-size: .72rem;
    font-weight: 500;
    letter-spacing: 0;
    text-transform: none;
    color: var(--muted);
    margin-bottom: .3rem;
}
.stat-value {
    font-family: var(--font-display);
    font-size: 1.72rem;
    font-weight: 700;
    letter-spacing: -.035em;
    color: var(--ink);
}
.stat-unit {font-size: .72rem; color: var(--muted); margin-left: .25rem; letter-spacing: 0;}

/* segmented tabs */
.stTabs [data-baseweb="tab-list"] {
    display: inline-flex;
    flex-wrap: wrap;
    gap: .2rem;
    overflow: visible;
    border-bottom: none;
    padding: .28rem;
    margin-top: .2rem;
    border-radius: 980px;
    background: rgba(var(--surface-rgb), .55);
    border: 1px solid var(--glass-border);
    box-shadow: inset 0 1px 2px var(--shadow-inset), var(--sheen);
    backdrop-filter: blur(24px) saturate(170%);
    -webkit-backdrop-filter: blur(24px) saturate(170%);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: none;
    border-radius: 980px;
    padding: .52rem 1.05rem;
    font-family: var(--font-sans);
    font-weight: 550;
    font-size: .78rem;
    letter-spacing: -.005em;
    color: var(--muted) !important;
    transition: color .2s ease, box-shadow .2s ease;
}
.stTabs [data-baseweb="tab"]:hover {color: var(--ink) !important; background: rgba(var(--surface-rgb), .55);}
.stTabs button[data-baseweb="tab"] {color: var(--muted) !important;}
.stTabs button[data-baseweb="tab"] p,
.stTabs button[data-baseweb="tab"] span,
.stTabs button[data-baseweb="tab"] div {color: var(--muted) !important;}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--seg-active) !important;
    color: var(--ink) !important;
    box-shadow: 0 2px 10px rgba(0,0,0,.10), var(--sheen);
}
.stTabs button[data-baseweb="tab"][aria-selected="true"] p,
.stTabs button[data-baseweb="tab"][aria-selected="true"] span,
.stTabs button[data-baseweb="tab"][aria-selected="true"] div {color: var(--ink) !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* numbered steps */
.step-head {display: flex; gap: .85rem; align-items: center; margin: 2.2rem 0 .1rem;}
.step-no {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: rgba(var(--accent-rgb), .10);
    border: 1px solid rgba(var(--accent-rgb), .16);
    font-family: var(--font-sans);
    font-size: .72rem;
    font-weight: 650;
    color: var(--accent-ink);
    flex: 0 0 auto;
}
.step-head h2 {
    font-family: var(--font-display);
    font-weight: 650;
    font-size: 1.62rem;
    line-height: 1.15;
    letter-spacing: -.03em;
    margin: 0;
    color: var(--ink);
}
.step-sub {margin: .35rem 0 1rem 2.6rem; color: var(--ink-soft); font-size: .92rem; line-height: 1.6; max-width: 72ch;}

/* guide */
.guide {
    border: 1px solid var(--glass-border);
    background: var(--glass);
    border-radius: 26px;
    padding: 1.25rem 1.4rem;
    margin: 1.3rem 0 0;
    box-shadow: var(--glass-shadow), var(--sheen);
    backdrop-filter: blur(26px) saturate(170%);
    -webkit-backdrop-filter: blur(26px) saturate(170%);
}
.guide-kicker {
    font-size: .68rem;
    font-weight: 650;
    letter-spacing: .07em;
    text-transform: uppercase;
    color: var(--accent-ink);
    margin-bottom: .9rem;
}
.guide-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem;}
.guide-item {border-top: 1px solid var(--rule); padding-top: .6rem;}
.guide-item b {
    display: block;
    font-size: .68rem;
    font-weight: 650;
    letter-spacing: .02em;
    text-transform: none;
    color: var(--muted);
    margin-bottom: .3rem;
}
.guide-item span {font-size: .85rem; line-height: 1.5; color: var(--ink-soft);}

/* result card */
.result {
    position: relative;
    overflow: hidden;
    border: 1px solid var(--glass-border);
    background: var(--glass);
    border-radius: 32px;
    padding: 1.7rem 1.8rem 1.55rem;
    margin-top: .35rem;
    box-shadow: var(--glass-shadow), var(--sheen);
    backdrop-filter: blur(34px) saturate(180%);
    -webkit-backdrop-filter: blur(34px) saturate(180%);
}
.result::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(90% 70% at 18% -10%, var(--sheen-overlay), transparent 60%);
}
.result > * {position: relative; z-index: 1;}
.result-top {display: flex; justify-content: space-between; gap: 2rem; align-items: flex-start; flex-wrap: wrap;}
.result-label {font-size: .72rem; font-weight: 600; letter-spacing: 0; text-transform: none; color: var(--muted);}
.result-value {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 3.9rem;
    line-height: 1;
    letter-spacing: -.055em;
    color: var(--ink);
    margin: .35rem 0 .4rem;
}
.result-value span {font-family: var(--font-sans); font-size: .95rem; font-weight: 500; letter-spacing: 0; color: var(--muted); margin-left: .45rem;}
.result-delta {font-size: .86rem; color: var(--ink-soft);}
.result-delta b {font-weight: 650; color: var(--accent-ink);}
.result-side {display: flex; gap: 2.2rem; padding-top: .2rem;}
.result-side span {display: block; font-size: .68rem; font-weight: 500; letter-spacing: 0; text-transform: none; color: var(--muted); margin-bottom: .25rem;}
.result-side b {font-family: var(--font-display); font-size: 1.12rem; font-weight: 650; color: var(--ink); white-space: nowrap;}

/* capacity tape */
.range {margin-top: 1.5rem;}
.range-track {
    position: relative;
    height: 26px;
    border-radius: 980px;
    background:
        repeating-linear-gradient(90deg, transparent 0 13px, var(--tick) 13px 14px),
        linear-gradient(180deg, var(--tape-1), var(--tape-2));
    border: 1px solid var(--track-border);
    box-shadow: inset 0 1px 4px var(--shadow-inset), inset 0 -1px 0 var(--track-highlight);
    margin: 2rem 0 .6rem;
}
.range-iqr {position: absolute; top: 0; bottom: 0; background: rgba(var(--sage-rgb), .38); border-radius: 980px;}
.range-median {position: absolute; top: -7px; bottom: -7px; width: 2px; background: var(--ink); border-radius: 980px; opacity: .35;}
.range-q {position: absolute; top: 3px; bottom: 3px; width: 1px; background: var(--q);}
.range-marker {
    position: absolute;
    top: 50%;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 28%, #8CCBFF, var(--accent) 55%, #0057B8);
    border: 2px solid var(--card);
    transform: translate(-50%, -50%);
    box-shadow: 0 4px 14px rgba(var(--accent-rgb), .45), inset 0 1px 1px rgba(255,255,255,.75);
    animation: breathe 3.6s ease-in-out infinite;
}
@keyframes breathe {
    0%, 100% {box-shadow: 0 4px 14px rgba(var(--accent-rgb), .35), 0 0 0 0 rgba(var(--accent-rgb), .30), inset 0 1px 1px rgba(255,255,255,.75);}
    50% {box-shadow: 0 4px 14px rgba(var(--accent-rgb), .45), 0 0 0 9px rgba(var(--accent-rgb), 0), inset 0 1px 1px rgba(255,255,255,.75);}
}
.range-marker span {
    position: absolute;
    bottom: 24px;
    left: 50%;
    transform: translateX(-50%);
    font-family: var(--font-sans);
    font-weight: 650;
    font-size: .68rem;
    color: var(--accent-ink);
    background: var(--card);
    border: 1px solid var(--glass-border);
    padding: .16rem .5rem;
    border-radius: 980px;
    white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0,0,0,.12), var(--sheen);
}
.range-labels {position: relative; height: 1rem; font-family: var(--font-sans); font-weight: 500; font-size: .62rem; letter-spacing: 0; color: var(--muted);}
.range-labels span {position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap;}
.range-labels span:first-child {left: 0 !important; transform: none;}
.range-labels span:last-child {left: auto !important; right: 0; transform: none;}

/* callouts */
.verdict {
    margin-top: 1.4rem;
    padding: .85rem 1rem .85rem 1.05rem;
    border: 1px solid rgba(var(--accent-rgb), .18);
    border-radius: 16px;
    background: rgba(var(--accent-rgb), .07);
    font-size: .9rem;
    line-height: 1.6;
    color: var(--ink-soft);
}
.verdict b {color: var(--ink);}
.verdict.warn {border-color: rgba(var(--warning-rgb), .28); background: rgba(var(--warning-rgb), .08);}

/* shortlist */
.shortlist-head {
    font-size: .68rem;
    font-weight: 650;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--accent-ink);
    margin: 1.7rem 0 .55rem;
    padding-top: 1rem;
    border-top: 1px solid var(--rule);
}
.shortlist-note {font-size: .8rem; color: var(--muted); margin-top: .35rem;}

/* section heads */
.section-title {
    font-family: var(--font-display);
    font-weight: 650;
    font-size: 1.65rem;
    letter-spacing: -.03em;
    margin: 2rem 0 .1rem;
    color: var(--ink);
}
.section-sub {color: var(--ink-soft); font-size: .92rem; line-height: 1.6; margin: .25rem 0 1rem; max-width: 72ch;}
.callout {
    border: 1px solid rgba(var(--accent-rgb), .18);
    border-radius: 16px;
    background: rgba(var(--accent-rgb), .07);
    padding: .85rem 1rem;
    margin: 1rem 0;
    color: var(--ink-soft);
    font-size: .9rem;
    line-height: 1.6;
}
.callout b {color: var(--ink);}
.warn {
    border: 1px solid rgba(var(--warning-rgb), .28);
    border-radius: 16px;
    background: rgba(var(--warning-rgb), .08);
    padding: .85rem 1rem;
    margin: 1rem 0;
    color: var(--ink-soft);
    font-size: .9rem;
    line-height: 1.6;
}

/* sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--rule);
    backdrop-filter: blur(40px) saturate(180%);
    -webkit-backdrop-filter: blur(40px) saturate(180%);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {background: transparent;}
[data-testid="stSidebar"] .block-container {padding-top: 1.6rem;}
.side-brand {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 1.55rem;
    letter-spacing: -.035em;
    color: var(--ink);
    line-height: 1.12;
}
.side-kicker {font-size: .62rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-top: .35rem;}
.side-head {font-size: .62rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 1.15rem 0 .45rem;}
.side-model {
    border: 1px solid var(--glass-border);
    background: var(--glass);
    border-radius: 18px;
    padding: .85rem .95rem;
    box-shadow: var(--sheen);
}
.side-model .row {display: flex; justify-content: space-between; align-items: baseline; padding: .18rem 0;}
.side-model .k {font-size: .76rem; color: var(--ink-soft);}
.side-model .v {font-family: var(--font-display); font-size: 1.02rem; font-weight: 650; color: var(--ink);}
.side-step {display: flex; gap: .6rem; font-size: .81rem; line-height: 1.45; color: var(--ink-soft); margin-bottom: .5rem;}
.side-step b {font-family: var(--font-sans); font-weight: 650; color: var(--accent-ink); font-size: .72rem; padding-top: .1rem;}

/* buttons */
.stButton > button, [data-testid="stDownloadButton"] > button {
    border-radius: 980px;
    font-family: var(--font-sans);
    font-weight: 550;
    font-size: .82rem;
    letter-spacing: -.005em;
    padding: .52rem 1.15rem;
    transition: transform .25s ease, background .25s ease, border-color .25s ease, box-shadow .25s ease;
}

/* widgets */
label, [data-testid="stWidgetLabel"] p {font-family: var(--font-sans); font-size: .82rem !important; color: var(--ink-soft); font-weight: 550;}
[data-testid="stCaptionContainer"] {color: var(--muted);}
div[data-baseweb="select"] > div {border-radius: 14px; border-color: var(--rule); background: var(--input-bg); box-shadow: var(--sheen);}
[data-testid="stNumberInput"] input {border-radius: 14px;}
[data-testid="stTextInput"] input {border-radius: 14px;}
[data-testid="stExpander"] details {border-radius: 20px; border-color: var(--glass-border); background: var(--glass); box-shadow: var(--sheen);}
[data-testid="stExpander"] summary {font-family: var(--font-sans); font-weight: 550; font-size: .8rem; color: var(--ink);}
[data-testid="stDataFrame"] {border: 1px solid var(--rule); border-radius: 18px; overflow: hidden; background: var(--plot-paper);}
[data-testid="stImage"] img {border: 1px solid var(--rule); border-radius: 22px; background: var(--plot-paper); box-shadow: 0 18px 40px -24px var(--shadow);}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 26px; border-color: var(--glass-border); background: var(--glass); box-shadow: var(--sheen);}
[data-testid="stFileUploaderDropzone"] {border-radius: 20px; background: rgba(var(--surface-rgb), .45); border-color: var(--rule);}
[data-testid="stAlert"] {border-radius: 16px; border: 1px solid var(--glass-border); background: var(--card); color: var(--ink);}

/* keyboard focus and pointer feedback */
:where(button, [role="tab"], [role="slider"], [role="combobox"], a, input, textarea, select):focus-visible {
    outline: 2px solid rgba(var(--accent-rgb), .72);
    outline-offset: 3px;
}
[role="tab"]:focus-visible {outline-offset: 1px;}
div[data-baseweb="select"] > div:focus-within,
[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(var(--accent-rgb), .16), var(--sheen) !important;
}
button:active {transform: scale(.985);}
a {color: var(--accent-ink); text-underline-offset: 2px;}
a:hover {color: var(--primary-hover);}

/* steady numerals while values update */
.stat-value, .side-score, .result-value, .result-side b, .range-labels {
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
}

/* quiet entrance motion */
@keyframes rise-in {
    from {opacity: 0; transform: translateY(12px);}
    to {opacity: 1; transform: translateY(0);}
}
.masthead {animation: rise-in .62s cubic-bezier(.22,.61,.36,1) both;}
.stat-strip {animation: rise-in .62s .05s cubic-bezier(.22,.61,.36,1) both;}
.stTabs {animation: rise-in .58s .10s cubic-bezier(.22,.61,.36,1) both;}
.guide, .result {animation: rise-in .62s .14s cubic-bezier(.22,.61,.36,1) both;}

@media (prefers-reduced-motion: reduce) {
    html {scroll-behavior: auto;}
    *, *::before, *::after {
        animation-duration: .001ms !important;
        animation-delay: 0ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .001ms !important;
    }
}

footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden; height: 0;}
[data-testid="stDecoration"] {display: none;}
#MainMenu {visibility: hidden;}

@media (max-width: 1000px) {
    .masthead {flex-direction: column; align-items: flex-start; gap: 1rem; padding: 1.6rem 1.5rem;}
    .masthead h1 {font-size: 2.95rem;}
    .masthead-side {text-align: left;}
    .stat-strip {grid-template-columns: 1fr 1fr;}
    .stat:nth-child(3) {border-left: 0; padding-left: 0;}
    .guide-grid {grid-template-columns: 1fr 1fr;}
    [data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
    [data-testid="stMainBlockContainer"] div[data-testid="stColumn"] {flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;}
    [data-testid="stMainBlockContainer"] .st-key-kpi_row div[data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] .st-key-prediction_row div[data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] .st-key-method_row div[data-testid="stColumn"] {flex: 1 1 0 !important; width: auto !important; min-width: 0 !important;}
}
@media (max-width: 640px) {
    .block-container {padding-top: 1rem; padding-left: 1rem; padding-right: 1rem;}
    .masthead {padding: 1.4rem 1.25rem; border-radius: 26px;}
    .masthead h1 {font-size: 2.25rem; letter-spacing: -.035em;}
    .dek {font-size: .94rem;}
    .stat-strip {grid-template-columns: 1fr; padding: .45rem .9rem; border-radius: 22px;}
    .stat {border-left: 0; padding-left: 0; border-top: 1px solid var(--rule);}
    .stat:first-child {border-top: 0;}
    .guide-grid {grid-template-columns: 1fr;}
    .result {padding: 1.35rem 1.25rem 1.2rem; border-radius: 26px;}
    .result-value {font-size: 2.8rem;}
    .result-side {gap: 1.2rem; flex-wrap: wrap;}
    .stTabs [data-baseweb="tab-list"] {
        display: flex;
        flex-wrap: nowrap;
        width: 100%;
        overflow-x: auto;
        scrollbar-width: none;
        -webkit-overflow-scrolling: touch;
    }
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {display: none;}
    .stTabs [data-baseweb="tab"] {flex: 0 0 auto; padding: .5rem .9rem; font-size: .74rem;}
    [data-testid="stMainBlockContainer"] .st-key-kpi_row div[data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] .st-key-prediction_row div[data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] .st-key-method_row div[data-testid="stColumn"] {flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;}
}
</style>
"""



# ---------------------------------------------------------------------------
# Data and artefact loading
# ---------------------------------------------------------------------------
def cache_token():
    """Hashable key that changes when artefacts or the dataset change."""
    stamps = []
    for path in (
        MODEL_PATH,
        META_PATH,
        IMPORTANCE_PATH,
        COMPARISON_PATH,
        DATASET_PATH,
    ):
        try:
            stamps.append(path.stat().st_mtime_ns)
        except OSError:
            stamps.append(0)
    return (st.session_state.get("reload_token", 0), *stamps)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_model(token):
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False, max_entries=1)
def load_metadata(token):
    with open(META_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False, max_entries=1)
def load_dataset(token):
    path = DATASET_PATH if DATASET_PATH.exists() else FALLBACK_DATASET
    if not path.exists():
        return None
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        frame = pd.read_excel(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed")]
    for column in frame.columns:
        frame[column] = frame[column].apply(
            lambda value: np.nan
            if isinstance(value, str) and value.strip() in {"-", ""}
            else value
        )
    for column in frame.columns:
        if column not in CATEGORICAL_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


@st.cache_data(show_spinner=False, max_entries=1)
def load_importance(token):
    return pd.read_csv(IMPORTANCE_PATH)


@st.cache_data(show_spinner=False, max_entries=1)
def load_comparison(token):
    return pd.read_csv(COMPARISON_PATH)


# ---------------------------------------------------------------------------
# Studio: cached simulation wrappers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=8)
def cached_column_simulation(token, params):
    return viz3d.column_simulation(**params)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_regeneration(token, params):
    return viz3d.regeneration_simulation(**params)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_design_space(token, base_values, n_neighbours):
    model = load_model(token)
    metadata = load_metadata(token)
    dataset = load_dataset(token)
    base_row = pd.DataFrame(
        [dict(zip(metadata["feature_columns"], base_values))]
    )
    return viz3d.design_space(model, metadata, dataset, base_row, n_neighbours)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pretty_label(label):
    """Display-safe version of a feature name."""
    return (
        str(label)
        .replace("℃", "°C")
        .replace("cm3g-1", "cm³/g")
        .replace("m2g-1", "m²/g")
        .replace("CO2", "CO₂")
    )


def category_label(value):
    """Disambiguate the whitespace variants present in the compiled dataset."""
    text = str(value).strip()
    if text == "None":
        return "None (not used)"
    if text != str(value):
        return f"{text} (dataset variant)"
    return text


CHART_LABELS = {
    "Organic Content on Adsorbent Basis (%)": "Organic content",
    "N Content on Adsorbent Basis (mmol/g)": "N content",
    "Pore Volume of Solid Support (cm3g-1)": "Pore volume",
    "Average Pore Diameters (nm)": "Pore diameter",
    "CO2 Concentration (vol%)": "CO₂ concentration",
    "Adsorption Temperature (℃)": "Temperature",
    "Amine 1 or Additive 1": "Amine 1",
    "MW or Mn (g/mol)": "MW / Mn",
    "BET Surface Area of Solid Support (m2g-1)": "BET area",
    "Amine_Fraction_1": "1° amine fraction",
    "Amine_Fraction_2": "2° amine fraction",
    "Amine_Fraction_3": "3° amine fraction",
    "Flow Rate (mL/min)": "Flow rate",
    "Adsorption Time (min)": "Adsorption time",
    "Relative Humidity (%)": "Relative humidity",
}


def chart_label(label):
    """Short, readable axis label for figures."""
    return CHART_LABELS.get(str(label), pretty_label(label))


def clamp(value, low, high):
    return float(max(low, min(high, value)))


def feature_stats(dataset, feature):
    series = pd.to_numeric(dataset[feature], errors="coerce").dropna()
    return {
        "min": float(series.min()),
        "max": float(series.max()),
        "median": float(series.median()),
        "q05": float(series.quantile(0.05)),
        "q95": float(series.quantile(0.95)),
    }


def category_options(model, metadata):
    preprocessor = model.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    return {
        feature: list(categories)
        for feature, categories in zip(metadata["categorical_features"], encoder.categories_)
    }


def build_input_row(values, metadata):
    """Turn raw GUI values into the exact 21-feature frame the model expects."""
    row = dict(values)

    total = row["ratio_1"] + row["ratio_2"] + row["ratio_3"]
    if total <= 0:
        fractions = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    else:
        fractions = (row["ratio_1"] / total, row["ratio_2"] / total, row["ratio_3"] / total)

    row["Amine_Fraction_1"] = fractions[0]
    row["Amine_Fraction_2"] = fractions[1]
    row["Amine_Fraction_3"] = fractions[2]

    return pd.DataFrame([{feature: row[feature] for feature in metadata["feature_columns"]}])


def predict_with_uncertainty(model, features):
    """Point prediction plus the spread of the individual forest trees."""
    prediction = float(model.predict(features)[0])

    preprocessor = model.named_steps.get("preprocessor")
    forest = model.named_steps.get("model")
    spread = float("nan")
    low = float("nan")
    high = float("nan")

    if preprocessor is not None and hasattr(forest, "estimators_"):
        transformed = preprocessor.transform(features)
        tree_predictions = np.array(
            [tree.predict(transformed)[0] for tree in forest.estimators_]
        )
        spread = float(tree_predictions.std())
        low, high = np.percentile(tree_predictions, [5, 95])

    return prediction, spread, float(low), float(high)


def sensitivity_curve(model, base_row, feature, dataset, points=45):
    series = pd.to_numeric(dataset[feature], errors="coerce").dropna()
    if series.empty:
        return None, None
    low, high = float(series.quantile(0.05)), float(series.quantile(0.95))
    if high <= low:
        low, high = float(series.min()), float(series.max())
    if high <= low:
        return None, None

    grid = np.linspace(low, high, points)
    rows = pd.concat([base_row] * points, ignore_index=True)
    rows[feature] = grid
    return grid, model.predict(rows)


def capacity_band(prediction, target_series):
    q25, q50, q75 = np.percentile(target_series.dropna(), [25, 50, 75])
    if prediction < q25:
        return "low", "bottom quartile", q25, q50, q75
    if prediction < q50:
        return "moderate–low", "lower half", q25, q50, q75
    if prediction < q75:
        return "moderate–high", "upper half", q25, q50, q75
    return "high", "top quartile", q25, q50, q75


def style_axes(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        axis.spines[spine].set_visible(False)
    axis.spines["bottom"].set_color(RULE)
    axis.tick_params(colors=MUTED, labelsize=8.5, length=0)


def reset_inputs():
    """Clear the predictor widgets so every input returns to its typical value."""
    for key in [key for key in st.session_state if key.startswith("in_")]:
        del st.session_state[key]


def toggle_theme():
    """Switch between the sand and retort palettes."""
    st.session_state["theme"] = (
        "dark" if st.session_state.get("theme", "light") == "light" else "light"
    )


def step_head(number, title, sub):
    st.markdown(
        f'<div class="step-head"><span class="step-no">{number}</span><h2>{title}</h2></div>'
        f'<div class="step-sub">{sub}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# UI blocks
# ---------------------------------------------------------------------------
def render_masthead(metadata):
    r2 = metadata["test_metrics"]["R2"]
    test_rows = metadata.get("test_rows", 0)
    st.markdown(
        f"""
        <div class="masthead">
            <div>
                <div class="eyebrow">ChE442 · Machine learning for chemical engineering</div>
                <h1>CO₂ capture capacity</h1>
                <p class="dek">
                    A screening model for amine-functionalised solid sorbents. Set a
                    formulation and process condition; the model estimates equilibrium
                    capacity in mmol CO₂ per gram of sorbent.
                </p>
            </div>
            <div class="masthead-side">
                <span class="side-label">Random Forest · 21 features</span>
                <span class="side-score">{r2:.3f}</span>
                <span class="side-sub">test R² · {test_rows:,} held-out experiments</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stats(metadata):
    test_metrics = metadata["test_metrics"]
    rows = metadata["train_rows"] + metadata["test_rows"]
    st.markdown(
        f"""
        <div class="stat-strip">
            <div class="stat"><span class="stat-label">Test R²</span><span class="stat-value">{test_metrics['R2']:.3f}</span></div>
            <div class="stat"><span class="stat-label">RMSE</span><span class="stat-value">{test_metrics['RMSE']:.3f}<span class="stat-unit">mmol/g</span></span></div>
            <div class="stat"><span class="stat-label">MAE</span><span class="stat-value">{test_metrics['MAE']:.3f}<span class="stat-unit">mmol/g</span></span></div>
            <div class="stat"><span class="stat-label">Experiments</span><span class="stat-value">{rows:,}<span class="stat-unit">cleaned</span></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_guide():
    st.markdown(
        """
        <div class="guide">
            <div class="guide-kicker">First time here? Four steps</div>
            <div class="guide-grid">
                <div class="guide-item"><b>01 · Choose</b><span>Pick the support and the amine — the two ingredients that define the sorbent.</span></div>
                <div class="guide-item"><b>02 · Load</b><span>Set organic and nitrogen content, then the texture: BET area, pore volume and pore size.</span></div>
                <div class="guide-item"><b>03 · Conditions</b><span>Set CO₂ concentration, temperature, humidity, flow rate and contact time.</span></div>
                <div class="guide-item"><b>04 · Read</b><span>Use the capacity, its tree spread and the what-if curve to compare candidate designs.</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_panel(prediction, spread, low, high, target_series):
    tmin, tmax = float(target_series.min()), float(target_series.max())
    q25, q50, q75 = (float(value) for value in target_series.quantile([0.25, 0.5, 0.75]).tolist())
    span = max(tmax - tmin, 1e-9)

    def to_percent(value):
        return 100.0 * (float(value) - tmin) / span

    marker = min(max(to_percent(prediction), 0.0), 100.0)
    iqr_left = to_percent(q25)
    iqr_width = max(to_percent(q75) - iqr_left, 0.0)
    median_left = to_percent(q50)
    delta = prediction - q50
    band, band_text, *_ = capacity_band(prediction, target_series)

    if prediction < 0:
        verdict_class = "warn"
        verdict = (
            "<b>Outside the physical range.</b> A negative capacity is not meaningful. "
            "Move the inputs back inside the training ranges before using this result."
        )
    elif prediction > tmax:
        verdict_class = "warn"
        verdict = (
            f"<b>Above the measured range.</b> The highest measured capacity is "
            f"{tmax:.2f} mmol/g. Treat this as an extrapolation, not a prediction."
        )
    else:
        verdict_class = ""
        verdict = (
            f"<b>{band.capitalize()} capacity.</b> This sits in the {band_text} of the "
            f"training distribution (quartiles {q25:.2f} / {q50:.2f} / {q75:.2f} mmol/g). "
            "Organic and nitrogen content are the strongest global drivers; pore volume "
            "and pore diameter control access to the amine sites."
        )

    spread_text = f"{spread:.3f}" if np.isfinite(spread) else "n/a"
    range_text = f"{low:.2f} – {high:.2f}" if np.isfinite(low) else "n/a"

    st.markdown(
        f"""
        <div class="result">
            <div class="result-top">
                <div>
                    <div class="result-label">Predicted capacity</div>
                    <div class="result-value">{prediction:.3f}<span>mmol CO₂ / g</span></div>
                    <div class="result-delta">Δ <b>{delta:+.3f}</b> vs training median ({q50:.3f} mmol/g)</div>
                </div>
                <div class="result-side">
                    <div><span>Ensemble spread (1σ)</span><b>{spread_text}</b></div>
                    <div><span>90% tree range</span><b>{range_text}</b></div>
                </div>
            </div>
            <div class="range">
                <div class="range-track">
                    <div class="range-iqr" style="left:{iqr_left:.2f}%; width:{iqr_width:.2f}%"></div>
                    <div class="range-q" style="left:{to_percent(q25):.2f}%"></div>
                    <div class="range-q" style="left:{to_percent(q75):.2f}%"></div>
                    <div class="range-median" style="left:{median_left:.2f}%"></div>
                    <div class="range-marker" style="left:{marker:.2f}%"><span>{prediction:.2f}</span></div>
                </div>
                <div class="range-labels">
                    <span style="left:0">{tmin:.2f}</span>
                    <span style="left:{median_left:.2f}%">median {q50:.2f}</span>
                    <span>{tmax:.2f}</span>
                </div>
            </div>
            <div class="verdict {verdict_class}">{verdict}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata, dev=False):
    rows = metadata.get("train_rows", 0) + metadata.get("test_rows", 0)
    n_features = len(metadata.get("feature_columns", []))
    try:
        updated = datetime.fromtimestamp(META_PATH.stat().st_mtime).strftime("%d %b %Y")
    except OSError:
        updated = "unknown"
    with st.sidebar:
        st.markdown(
            '<div class="side-brand">CO₂ capture<br>screening tool</div>'
            '<div class="side-kicker">ChE442 · ML project</div>',
            unsafe_allow_html=True,
        )
        if dev:
            st.caption("Local build — retraining is in the Backend tab.")

        st.markdown('<div class="side-head">Model</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="side-model">
                <div class="row"><span class="k">Test R²</span><span class="v">{metadata['test_metrics']['R2']:.3f}</span></div>
                <div class="row"><span class="k">RMSE</span><span class="v">{metadata['test_metrics']['RMSE']:.3f}</span></div>
                <div class="row"><span class="k">CV RMSE</span><span class="v">{metadata['cv_rmse_optimised']:.3f}</span></div>
                <div class="row"><span class="k">Ridge CV</span><span class="v">{metadata['cv_rmse_ridge']:.3f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"RMSE in mmol/g · {rows:,} cleaned experiments · {n_features} features")
        st.caption(f"Artefacts updated {updated}")

        st.markdown('<div class="side-head">Quick start</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="side-step"><b>01</b><span>Choose support and amine.</span></div>
            <div class="side-step"><b>02</b><span>Set loading and texture values.</span></div>
            <div class="side-step"><b>03</b><span>Set the adsorption conditions.</span></div>
            <div class="side-step"><b>04</b><span>Read the prediction and its spread.</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-head">Mode</div>', unsafe_allow_html=True)
        st.toggle(
            "Simple mode (recommended)",
            value=st.session_state.get("simple_mode", True),
            key="simple_mode",
            help="Shows only the essentials. Turn off for 3D visuals and advanced options.",
        )

        st.markdown('<div class="side-head">Controls</div>', unsafe_allow_html=True)
        guide_open = st.session_state.get("show_guide", True)
        if st.button(
            "Hide guide" if guide_open else "Show guide",
            key="toggle_guide",
            width="stretch",
        ):
            st.session_state["show_guide"] = not guide_open
            st.rerun()
        st.button("Reset inputs", key="reset_inputs", width="stretch", on_click=reset_inputs)

        st.markdown('<div class="side-head">Appearance</div>', unsafe_allow_html=True)
        current_theme = st.session_state.get("theme", "light")
        st.button(
            "Switch to light mode" if current_theme == "dark" else "Switch to dark mode",
            key="theme_switch",
            width="stretch",
            on_click=toggle_theme,
        )

        if not st.session_state.get("simple_mode", True):
            st.markdown('<div class="side-head">Files</div>', unsafe_allow_html=True)
            st.markdown(
                "<div style='font-family:var(--font-sans); font-size:.72rem; line-height:1.7; color:var(--ink-soft);'>"
                "best_model.joblib<br>model_metadata.json<br>feature_importance.csv</div>",
                unsafe_allow_html=True,
            )
        st.caption(f"v{APP_VERSION} · offline-ready · all assets served locally")

        with st.expander("Limits", expanded=False):
            st.write(
                "- Trained on literature data from 52 studies; unmeasured batch "
                "effects remain.\n"
                "- Valid for interpolation inside the training ranges, not for "
                "extrapolation to new chemistries.\n"
                "- Feature importance is predictive, not causal.\n"
                "- The tree spread is an ensemble diagnostic, not a calibrated "
                "confidence interval."
            )


def canonicalize_columns(frame):
    """Map common header variants onto the names the pipeline expects."""
    canonical = {
        re.sub(r"\s+", " ", name).strip().lower(): name for name in RAW_COLUMNS
    }
    renamed = {}
    for column in frame.columns:
        key = re.sub(r"\s+", " ", str(column)).strip().lower()
        key = key.replace("°c", "℃").replace("co₂", "co2")
        renamed[column] = canonical.get(key, str(column).strip())
    return frame.rename(columns=renamed)


def clean_uploaded_dataset(frame):
    """Apply the same basic cleaning as load_dataset, without fitting anything."""
    frame = canonicalize_columns(frame)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed")]
    for column in frame.columns:
        frame[column] = frame[column].apply(
            lambda value: np.nan
            if isinstance(value, str) and value.strip() in {"-", ""}
            else value
        )
    for column in frame.columns:
        if column not in CATEGORICAL_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def read_uploaded_dataset(uploaded):
    payload = uploaded.getvalue()
    if uploaded.name.lower().endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(payload))
    else:
        frame = pd.read_excel(io.BytesIO(payload))
    return clean_uploaded_dataset(frame)


def validate_dataset(frame):
    missing = [column for column in REQUIRED_RAW_COLUMNS if column not in frame.columns]
    warnings = []
    if missing:
        return False, missing, warnings
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    if target.notna().sum() == 0:
        return False, [f"{TARGET} has no numeric values"], warnings
    if len(frame) < 100:
        warnings.append(
            f"Only {len(frame):,} rows. The model needs enough data to train and test."
        )
    if target.isna().mean() > 0.5:
        warnings.append("More than half of the target values are missing.")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        warnings.append(f"{duplicates:,} duplicate rows will be removed by the pipeline.")
    return True, [], warnings


def dataset_audit(frame):
    target = (
        pd.to_numeric(frame[TARGET], errors="coerce")
        if TARGET in frame
        else pd.Series(dtype=float)
    )
    numeric = frame.drop(columns=[TARGET], errors="ignore").select_dtypes(
        include="number"
    )
    rows = [
        ("Rows", f"{len(frame):,}"),
        ("Columns", f"{frame.shape[1]:,}"),
        ("Duplicate rows", f"{int(frame.duplicated().sum()):,}"),
        ("Missing target", f"{int(target.isna().sum()):,}"),
        ("Target min", f"{target.min():.3f}" if target.notna().any() else "—"),
        ("Target median", f"{target.median():.3f}" if target.notna().any() else "—"),
        ("Target max", f"{target.max():.3f}" if target.notna().any() else "—"),
        ("Numeric columns", f"{numeric.shape[1]:,}"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Value"])


def save_uploaded_dataset(uploaded):
    """Validate an upload, back up the current file and make it the active dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    frame = read_uploaded_dataset(uploaded)
    ok, missing, warnings = validate_dataset(frame)
    if not ok:
        return False, frame, missing, warnings
    # Keep exactly the schema the pipeline expects; optional leakage columns are
    # filled with NaN and dropped by the pipeline's own leakage audit.
    frame = frame.reindex(columns=RAW_COLUMNS)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if DATASET_PATH.exists():
        shutil.copy2(DATASET_PATH, BACKUP_DIR / f"dataset_{timestamp}.csv")
        if not ORIGINAL_DATASET_PATH.exists():
            shutil.copy2(DATASET_PATH, ORIGINAL_DATASET_PATH)
    frame.to_csv(DATASET_PATH, index=False)
    frame.to_csv(UPLOAD_DIR / f"upload_{timestamp}.csv", index=False)
    return True, frame, [], warnings


def clear_artefact_caches():
    """Drop cached artefacts and force the next rerun to read from disk."""
    load_model.clear()
    load_metadata.clear()
    load_dataset.clear()
    load_importance.clear()
    load_comparison.clear()
    st.session_state["reload_token"] = st.session_state.get("reload_token", 0) + 1


def run_pipeline():
    """Run the backend training script in place; return (exit code, log)."""
    started = datetime.now()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONUNBUFFERED"] = "1"
    command = [sys.executable, str(BASE_DIR / "co2_capture_ml_pipeline.py")]
    try:
        result = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            env=environment,
        )
        returncode = result.returncode
        stdout = result.stdout
        stderr = result.stderr
    except Exception as exc:
        returncode = 1
        stdout = ""
        stderr = f"{type(exc).__name__}: {exc}"
    finished = datetime.now()
    seconds = (finished - started).total_seconds()
    log = (
        f"$ {' '.join(command)}\n"
        f"working directory: {BASE_DIR}\n"
        f"started {started:%d %b %Y · %H:%M:%S} · finished {finished:%H:%M:%S} · "
        f"exit {returncode} · {seconds:.0f} s\n"
        "MPLBACKEND=Agg · PYTHONUNBUFFERED=1\n\n"
        f"{stdout.strip()}"
    )
    if stderr.strip():
        log += f"\n\n[stderr]\n{stderr.strip()}"
    try:
        LOG_PATH.write_text(log, encoding="utf-8")
    except OSError:
        pass
    return returncode, log


def artefact_row(path):
    if path.exists():
        stat = path.stat()
        return {
            "Artefact": path.name,
            "Modified": datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %Y · %H:%M"),
            "Size": f"{stat.st_size / 1024:.1f} KB",
            "Status": "present",
        }
    return {
        "Artefact": path.name,
        "Modified": "—",
        "Size": "—",
        "Status": "missing",
    }


PLOT_CAPTIONS = {
    "01_target_distribution.png": "Target distribution",
    "02_missing_values.png": "Missing values by column",
    "03_correlation_heatmap.png": "Numeric correlation heatmap",
    "04_parity_plot.png": "Parity plot — predicted vs actual",
    "05_residuals.png": "Residual plot — error vs prediction",
    "06_model_comparison.png": "Baseline vs optimised model",
    "07_feature_importance.png": "Feature importance",
    "08_sensitivity_partial_dependence.png": "Sensitivity / partial dependence",
    "09_learning_curve.png": "Learning curve",
}


def render_plot_gallery(expanded=False):
    plots = sorted(PLOTS_DIR.glob("*.png"))
    with st.expander(f"Generated plots ({len(plots)})", expanded=expanded):
        if not plots:
            st.caption("No plots yet. Run the pipeline to generate them.")
            return
        st.caption(
            "Every figure written to outputs/plots by the last pipeline run. "
            "Open a figure to inspect it at full size."
        )
        columns = st.columns(2)
        for index, path in enumerate(plots):
            with columns[index % 2]:
                st.image(
                    str(path),
                    caption=PLOT_CAPTIONS.get(path.name, path.name),
                    width="stretch",
                )
                st.caption(
                    f"{path.name} · "
                    f"{datetime.fromtimestamp(path.stat().st_mtime):%d %b %Y · %H:%M}"
                )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in plots:
                bundle.write(path, arcname=path.name)
        st.download_button(
            "Download all plots (.zip)",
            data=buffer.getvalue(),
            file_name="co2_capture_plots.zip",
            mime="application/zip",
            key="download_plots",
        )


def render_backend_tab(metadata):
    """Local-only tab: dataset, artefacts, retrain, reload, full log and plots."""
    st.markdown('<div class="section-title">Backend and training</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">This tab is only rendered by <code>app_local.py</code>. '
        "It can replace the active dataset, retrain the pipeline, reload refreshed "
        "artefacts and show the complete console output and plots. The hosted build "
        "(<code>app.py</code>) never exposes these controls.</div>",
        unsafe_allow_html=True,
    )

    # Keep a pristine copy of the bundled dataset for the restore control.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_PATH.exists() and not ORIGINAL_DATASET_PATH.exists():
        shutil.copy2(DATASET_PATH, ORIGINAL_DATASET_PATH)

    # Clear a previously applied upload before the widget is re-created.
    if st.session_state.pop("reset_dataset_upload", False):
        st.session_state.pop("dataset_upload", None)

    # ------------------------------------------------------------------
    # Dataset audit and upload
    # ------------------------------------------------------------------
    st.markdown("### Active dataset")
    active = load_dataset(cache_token())
    if active is not None:
        source = DATASET_PATH if DATASET_PATH.exists() else FALLBACK_DATASET
        st.caption(
            f"Source: {source.name} · {len(active):,} rows · "
            f"{active.shape[1]:,} columns"
        )
        st.dataframe(dataset_audit(active), hide_index=True, width="stretch")
        missing = (
            active.isna().mean().sort_values(ascending=False).head(8).mul(100).round(1)
        )
        missing = missing[missing > 0]
        if len(missing):
            st.caption("Most incomplete columns (% missing)")
            st.dataframe(
                missing.rename("Missing (%)").reset_index(),
                hide_index=True,
                width="stretch",
            )
    else:
        st.warning("No dataset is loaded. Upload a CSV or Excel file below.")

    st.markdown("### Replace the dataset")
    st.caption(
        "Upload a CSV or Excel file with the same columns as the bundled dataset. "
        "The app validates it, backs up the current file to data/backups/, writes the "
        "active dataset to dataset.csv, and then you can retrain."
    )
    uploaded = st.file_uploader(
        "Browse for a dataset",
        type=["csv", "xlsx", "xls"],
        key="dataset_upload",
        help="CSV, XLSX or XLS. Use dataset.csv as the column template.",
    )
    if uploaded is not None:
        try:
            preview = read_uploaded_dataset(uploaded)
            ok, missing, warnings = validate_dataset(preview)
        except Exception as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")
            st.caption(
                "If an .xls workbook cannot be read, save it as .xlsx or .csv and try again."
            )
        else:
            st.caption(
                f"{uploaded.name} · {len(preview):,} rows · "
                f"{preview.shape[1]:,} columns"
            )
            st.dataframe(preview.head(8), hide_index=True, width="stretch")
            if ok:
                st.success("The uploaded file has the required columns.")
            else:
                st.error("Missing required columns: " + ", ".join(missing))
                st.caption("Use the bundled dataset.csv as the column template.")
            for warning in warnings:
                st.warning(warning)
            if ok:
                apply_col, restore_col, _ = st.columns([1.2, 1.2, 2])
                if apply_col.button(
                    "Use this dataset",
                    key="apply_dataset",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        saved, frame, _, _ = save_uploaded_dataset(uploaded)
                    except Exception as exc:
                        st.error(f"Could not save the dataset: {exc}")
                    else:
                        if saved:
                            clear_artefact_caches()
                            st.session_state["dataset_notice"] = (
                                f"Dataset replaced with {uploaded.name} "
                                f"({len(frame):,} rows). Retrain to refit the model."
                            )
                            st.session_state["reset_dataset_upload"] = True
                            st.rerun()
                if ORIGINAL_DATASET_PATH.exists() and restore_col.button(
                    "Restore bundled dataset",
                    key="restore_dataset",
                    width="stretch",
                ):
                    shutil.copy2(ORIGINAL_DATASET_PATH, DATASET_PATH)
                    clear_artefact_caches()
                    st.session_state["dataset_notice"] = (
                        "Bundled dataset restored. Retrain to refit the model."
                    )
                    st.session_state["reset_dataset_upload"] = True
                    st.rerun()

    notice = st.session_state.pop("dataset_notice", None)
    if notice:
        st.success(notice)

    # ------------------------------------------------------------------
    # Artefact status
    # ------------------------------------------------------------------
    artefacts = [MODEL_PATH, META_PATH, IMPORTANCE_PATH, COMPARISON_PATH]
    present = sum(path.exists() for path in artefacts)
    newest = max(
        (path.stat().st_mtime for path in artefacts if path.exists()),
        default=None,
    )
    newest_text = (
        datetime.fromtimestamp(newest).strftime("%d %b %Y · %H:%M")
        if newest is not None
        else "not trained"
    )

    st.markdown("### Artefacts")
    st.markdown(
        f"""
        <div class="stat-strip three">
            <div class="stat"><span class="stat-label">Artefacts present</span><span class="stat-value">{present} / {len(artefacts)}</span></div>
            <div class="stat"><span class="stat-label">Last trained</span><span class="stat-value" style="font-size:1rem;">{newest_text}</span></div>
            <div class="stat"><span class="stat-label">Training rows</span><span class="stat-value">{metadata['train_rows']:,}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(
        pd.DataFrame([artefact_row(path) for path in artefacts]),
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        '<div class="callout"><b>What retraining does.</b> The button below runs '
        "<code>co2_capture_ml_pipeline.py</code> with the project folder as the working "
        "directory. It re-reads <code>dataset.csv</code>, refits the preprocessing "
        "pipeline and Random Forest, rewrites everything in <code>outputs/</code>, and "
        "then clears the app cache. The pipeline file itself is never modified.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Refresh or retrain")
    col_a, col_b, _ = st.columns([1, 1, 2])
    if col_a.button("Reload from disk", key="reload_artefacts", width="stretch"):
        clear_artefact_caches()
        st.session_state["reload_notice"] = (
            "Reloaded model, metadata and dataset from disk."
        )
        st.rerun()
    retrain_clicked = col_b.button(
        "Retrain model",
        key="retrain_model",
        type="primary",
        width="stretch",
    )

    if retrain_clicked:
        with st.status("Running co2_capture_ml_pipeline.py …", expanded=True) as status:
            returncode, log = run_pipeline()
            st.session_state["train_log"] = log
            st.session_state["train_exit"] = returncode
            if returncode == 0:
                status.update(
                    label="Training complete — reloading artefacts", state="complete"
                )
            else:
                status.update(label="Training failed", state="error")
                st.code(log, language="text")
        if returncode == 0:
            clear_artefact_caches()
            st.session_state["reload_notice"] = (
                "Training finished and artefacts reloaded."
            )
            st.rerun()

    notice = st.session_state.pop("reload_notice", None)
    if notice:
        st.success(notice)

    # The file is authoritative: both in-app retraining and run.sh/run.ps1
    # write it, so an external run is never masked by an older in-app log.
    log = None
    log_source = None
    if LOG_PATH.exists():
        try:
            log = LOG_PATH.read_text(encoding="utf-8")
            log_source = "outputs/logs/training_log.txt"
        except OSError:
            log = None
    if not log:
        log = st.session_state.get("train_log")
        log_source = "in-app run"
    with st.expander("Training log", expanded=bool(log)):
        if log:
            st.caption(f"Source: {log_source} · complete console output")
            st.code(log, language="text")
            st.download_button(
                "Download training log",
                data=log.encode("utf-8"),
                file_name="training_log.txt",
                mime="text/plain",
                key="download_log",
            )
            st.caption(
                "Every figure written by this run is shown in the gallery below."
            )
        else:
            st.caption(
                "No training run yet. Press Retrain model, or run ./run.ps1 / ./run.sh "
                "in a terminal. External runs write outputs/logs/training_log.txt, "
                "which appears here automatically."
            )

    render_plot_gallery(expanded=bool(log))

    st.markdown("### Active model settings")
    params = metadata.get("best_params", {})
    if params:
        st.dataframe(
            pd.DataFrame(
                {
                    "Parameter": [
                        key.replace("model__", "") for key in params
                    ],
                    "Value": [str(value) for value in params.values()],
                }
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Read from outputs/model_metadata.json. The search space and tuning logic live "
        "in co2_capture_ml_pipeline.py — edit them there, then retrain from this tab."
    )


def render_predict_tab(model, metadata, dataset):
    target_series = dataset[TARGET].dropna() if dataset is not None else pd.Series(dtype=float)
    options = category_options(model, metadata)

    def default_index(feature, preferred):
        choices = options[feature]
        return choices.index(preferred) if preferred in choices else 0

    show_guide = st.session_state.get("show_guide", True)
    if show_guide:
        render_guide()

    # ------------------------------------------------------------------
    # 01 — Sorbent identity
    # ------------------------------------------------------------------
    step_head(
        "01",
        "Sorbent identity",
        "The support sets the pore structure; the amine is the CO₂-reactive phase. "
        "Choose “None (not used)” for a secondary amine or additive that is absent.",
    )

    col_a, col_b = st.columns(2)
    support = col_a.selectbox(
        "Support material",
        options["Support"],
        index=default_index("Support", "SBA-15"),
        format_func=category_label,
        key="in_support",
        help="Porous support identity; controls texture and amine dispersion.",
    )
    amine_1 = col_b.selectbox(
        "Amine 1 / additive 1",
        options["Amine 1 or Additive 1"],
        index=default_index("Amine 1 or Additive 1", "TEPA"),
        format_func=category_label,
        key="in_amine1",
        help="Primary amine or additive; the main CO₂-reactive species.",
    )

    with st.expander("More sorbent options (optional)", expanded=False):
        col_a, col_b = st.columns(2)
        amine_2 = col_a.selectbox(
            "Amine 2 / additive 2",
            options["Amine 2 or Additve 2"],
            index=default_index("Amine 2 or Additve 2", "None"),
            format_func=category_label,
            key="in_amine2",
            help="Secondary amine or additive; choose None when not used.",
        )
        additive_3 = col_b.selectbox(
            "Additive 3",
            options["Addtive 3"],
            index=default_index("Addtive 3", "None"),
            format_func=category_label,
            key="in_add3",
            help="Third additive; choose None when not used.",
        )

        st.markdown(
            '<div style="font-family:var(--font-sans); font-size:.62rem; '
            'letter-spacing:.12em; text-transform:uppercase; color:var(--muted); margin:.55rem 0 .1rem;">'
            "Amine speciation</div>",
            unsafe_allow_html=True,
        )
        col_a, col_b, col_c = st.columns(3)
        ratio_1 = col_a.number_input(
            "1° amine share",
            min_value=0.0,
            max_value=100.0,
            value=33.3,
            step=0.1,
            key="in_r1",
            help="Relative amount of primary amine. The three shares are normalised automatically.",
        )
        ratio_2 = col_b.number_input(
            "2° amine share",
            min_value=0.0,
            max_value=100.0,
            value=33.3,
            step=0.1,
            key="in_r2",
            help="Relative amount of secondary amine.",
        )
        ratio_3 = col_c.number_input(
            "3° amine share",
            min_value=0.0,
            max_value=100.0,
            value=33.3,
            step=0.1,
            key="in_r3",
            help="Relative amount of tertiary amine.",
        )
        ratio_total = ratio_1 + ratio_2 + ratio_3
        if ratio_total > 0:
            st.caption(
                "Normalised fractions — "
                f"1°: **{ratio_1 / ratio_total:.2f}**, "
                f"2°: **{ratio_2 / ratio_total:.2f}**, "
                f"3°: **{ratio_3 / ratio_total:.2f}**"
            )
        else:
            st.warning("At least one amine share must be greater than zero.")


    # ------------------------------------------------------------------
    # 02 — Loading and texture
    # ------------------------------------------------------------------
    step_head(
        "02",
        "Loading and texture",
        "Organic and nitrogen content describe how much amine is present and how many "
        "reactive sites it carries. Surface area, pore volume and pore diameter describe "
        "whether CO₂ can reach those sites.",
    )

    organic_stats = feature_stats(dataset, "Organic Content on Adsorbent Basis (%)")
    nitrogen_stats = feature_stats(dataset, "N Content on Adsorbent Basis (mmol/g)")
    col_a, col_b = st.columns(2)
    organic = col_a.slider(
        "Organic content (%)",
        *SLIDER_SPECS["Organic Content on Adsorbent Basis (%)"][:2],
        value=clamp(organic_stats["median"], *SLIDER_SPECS["Organic Content on Adsorbent Basis (%)"][:2]),
        step=SLIDER_SPECS["Organic Content on Adsorbent Basis (%)"][2],
        key="in_organic",
        help="Mass fraction of the organic (amine) phase on the adsorbent.",
    )
    nitrogen = col_b.slider(
        "N content (mmol/g)",
        *SLIDER_SPECS["N Content on Adsorbent Basis (mmol/g)"][:2],
        value=clamp(nitrogen_stats["median"], *SLIDER_SPECS["N Content on Adsorbent Basis (mmol/g)"][:2]),
        step=SLIDER_SPECS["N Content on Adsorbent Basis (mmol/g)"][2],
        key="in_n",
        help="Nitrogen content, a proxy for reactive amine site density.",
    )

    with st.expander("More material settings (optional)", expanded=False):
        bet_stats = feature_stats(dataset, "BET Surface Area of Solid Support (m2g-1)")
        pore_volume_stats = feature_stats(dataset, "Pore Volume of Solid Support (cm3g-1)")
        col_a, col_b = st.columns(2)
        bet = col_a.slider(
            "BET surface area (m²/g)",
            *SLIDER_SPECS["BET Surface Area of Solid Support (m2g-1)"][:2],
            value=clamp(bet_stats["median"], *SLIDER_SPECS["BET Surface Area of Solid Support (m2g-1)"][:2]),
            step=SLIDER_SPECS["BET Surface Area of Solid Support (m2g-1)"][2],
            key="in_bet",
            help="Surface area; affects amine dispersion and accessibility.",
        )
        pore_volume = col_b.slider(
            "Pore volume (cm³/g)",
            *SLIDER_SPECS["Pore Volume of Solid Support (cm3g-1)"][:2],
            value=clamp(pore_volume_stats["median"], *SLIDER_SPECS["Pore Volume of Solid Support (cm3g-1)"][:2]),
            step=SLIDER_SPECS["Pore Volume of Solid Support (cm3g-1)"][2],
            key="in_pv",
            help="Pore space available for CO₂ diffusion.",
        )

        pore_diameter_stats = feature_stats(dataset, "Average Pore Diameters (nm)")
        mw_stats = feature_stats(dataset, "MW or Mn (g/mol)")
        col_a, col_b = st.columns(2)
        pore_diameter = col_a.slider(
            "Average pore diameter (nm)",
            *SLIDER_SPECS["Average Pore Diameters (nm)"][:2],
            value=clamp(pore_diameter_stats["median"], *SLIDER_SPECS["Average Pore Diameters (nm)"][:2]),
            step=SLIDER_SPECS["Average Pore Diameters (nm)"][2],
            key="in_pd",
            help="Average pore size; controls diffusion and steric accessibility.",
        )
        molecular_weight = col_b.number_input(
            "MW or Mn (g/mol)",
            min_value=60.0,
            max_value=36000.0,
            value=clamp(mw_stats["median"], 60.0, 36000.0),
            step=10.0,
            key="in_mw",
            help="Molecular weight of the amine or polymer.",
        )

        col_a, col_b, col_c = st.columns(3)
        amine_2_ratio = col_a.number_input(
            "Amine 2 : Amine 1",
            min_value=0.0,
            max_value=6.0,
            value=0.0,
            step=0.1,
            key="in_r21",
            help="Molar ratio of amine 2 to amine 1.",
        )
        additive_3_ratio = col_b.number_input(
            "Additive 3 : Amine 1",
            min_value=0.0,
            max_value=0.438,
            value=0.0,
            step=0.01,
            key="in_r31",
            help="Molar ratio of additive 3 to amine 1.",
        )
        oh_n_ratio = col_c.number_input(
            "OH : N ratio",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            key="in_ohn",
            help="Hydroxyl-to-nitrogen ratio; affects the carbamate/bicarbonate pathway.",
        )

    # ------------------------------------------------------------------
    # 03 — Process conditions
    # ------------------------------------------------------------------
    step_head(
        "03",
        "Process conditions",
        "These are the adsorption test conditions. The training-data context shows the "
        "range the model actually saw — values outside it are extrapolations.",
    )

    co2_stats = feature_stats(dataset, "CO2 Concentration (vol%)")
    temperature_stats = feature_stats(dataset, "Adsorption Temperature (℃)")
    col_a, col_b = st.columns(2)
    co2_concentration = col_a.slider(
        "CO₂ concentration (vol%)",
        *SLIDER_SPECS["CO2 Concentration (vol%)"][:2],
        value=clamp(co2_stats["median"], *SLIDER_SPECS["CO2 Concentration (vol%)"][:2]),
        step=SLIDER_SPECS["CO2 Concentration (vol%)"][2],
        key="in_co2",
        help="CO₂ concentration in the feed; sets the adsorption driving force.",
    )
    temperature = col_b.slider(
        "Adsorption temperature (°C)",
        *SLIDER_SPECS["Adsorption Temperature (℃)"][:2],
        value=clamp(temperature_stats["median"], *SLIDER_SPECS["Adsorption Temperature (℃)"][:2]),
        step=SLIDER_SPECS["Adsorption Temperature (℃)"][2],
        key="in_temp",
        help="Adsorption temperature. In this literature dataset the marginal trend is confounded.",
    )

    with st.expander("More process settings (optional)", expanded=False):
        humidity_stats = feature_stats(dataset, "Relative Humidity (%)")
        flow_stats = feature_stats(dataset, "Flow Rate (mL/min)")
        col_a, col_b = st.columns(2)
        humidity = col_a.slider(
            "Relative humidity (%)",
            *SLIDER_SPECS["Relative Humidity (%)"][:2],
            value=clamp(humidity_stats["median"], *SLIDER_SPECS["Relative Humidity (%)"][:2]),
            step=SLIDER_SPECS["Relative Humidity (%)"][2],
            key="in_rh",
            help="Water vapour can promote bicarbonate formation but competes for amine sites.",
        )
        flow_rate = col_b.slider(
            "Flow rate (mL/min)",
            *SLIDER_SPECS["Flow Rate (mL/min)"][:2],
            value=clamp(flow_stats["median"], *SLIDER_SPECS["Flow Rate (mL/min)"][:2]),
            step=SLIDER_SPECS["Flow Rate (mL/min)"][2],
            key="in_flow",
            help="Feed flow rate; affects residence time and approach to equilibrium.",
        )

        time_stats = feature_stats(dataset, "Adsorption Time (min)")
        col_c, _ = st.columns(2)
        adsorption_time = col_c.slider(
            "Adsorption time (min)",
            *SLIDER_SPECS["Adsorption Time (min)"][:2],
            value=clamp(time_stats["median"], *SLIDER_SPECS["Adsorption Time (min)"][:2]),
            step=SLIDER_SPECS["Adsorption Time (min)"][2],
            key="in_time",
            help="Contact time; longer times approach equilibrium capacity.",
        )

    st.markdown(
        f'<div style="border-left:1px solid var(--rule); padding:.1rem 0 .1rem 1rem; margin-top:.4rem;">'
        '<div style="font-family:var(--font-sans); font-size:.61rem; letter-spacing:.12em; '
        'text-transform:uppercase; color:var(--muted); margin-bottom:.35rem;">Training-data context</div>'
        f'<div style="font-size:.82rem; line-height:1.65; color:var(--ink-soft);">'
        f"Capacity {target_series.min():.2f}–{target_series.max():.2f} mmol/g · "
        f"Median {target_series.median():.2f} · IQR "
        f"{target_series.quantile(0.25):.2f}–{target_series.quantile(0.75):.2f}</div>"
        '<div style="font-size:.76rem; color:var(--muted); margin-top:.35rem;">'
        "Outside this range the model is extrapolating.</div></div>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 04 — Result
    # ------------------------------------------------------------------
    values = {
        "Support": support,
        "Amine 1 or Additive 1": amine_1,
        "MW or Mn (g/mol)": molecular_weight,
        "Organic Content on Adsorbent Basis (%)": organic,
        "N Content on Adsorbent Basis (mmol/g)": nitrogen,
        "Amine 2 or Additve 2": amine_2,
        "Addtive 3": additive_3,
        "Amine 2 or Additive 2  to Amine 1 Ratio": amine_2_ratio,
        "Additive 3 to Amine 1 Ratio": additive_3_ratio,
        "OH to N ratio": oh_n_ratio,
        "BET Surface Area of Solid Support (m2g-1)": bet,
        "Pore Volume of Solid Support (cm3g-1)": pore_volume,
        "Average Pore Diameters (nm)": pore_diameter,
        "Relative Humidity (%)": humidity,
        "CO2 Concentration (vol%)": co2_concentration,
        "Flow Rate (mL/min)": flow_rate,
        "Adsorption Time (min)": adsorption_time,
        "Adsorption Temperature (℃)": temperature,
        "ratio_1": ratio_1,
        "ratio_2": ratio_2,
        "ratio_3": ratio_3,
    }

    features = build_input_row(values, metadata)
    prediction, spread, low, high = predict_with_uncertainty(model, features)
    # The 3D visuals tab reuses this exact design so both tabs always agree.
    st.session_state["studio_design_row"] = features.iloc[0].to_dict()
    st.session_state["studio_design_values"] = dict(values)
    st.session_state["studio_prediction"] = float(prediction)
    forest = model.named_steps.get("model")
    n_trees = (
        len(forest.estimators_)
        if forest is not None and hasattr(forest, "estimators_")
        else None
    )
    tree_text = f"{n_trees} trees" if n_trees else "the ensemble"

    step_head(
        "04",
        "Result",
        f"The forest prediction is the mean of {tree_text}. The spread shows how much "
        "those trees disagree — a wide spread means the design sits in a region the "
        "data does not pin down well.",
    )
    render_result_panel(prediction, spread, low, high, target_series)
    st.caption(
        "Screening estimate, not a measurement. Confirm shortlisted candidates with "
        "synthesis and breakthrough experiments."
    )

    save_col, note_col = st.columns([1.1, 3.2])
    if save_col.button("Save to shortlist", key="save_design", width="stretch"):
        saved = st.session_state.setdefault("saved_designs", [])
        saved.append(
            {
                "Design": f"D{len(saved) + 1}",
                "Support": support,
                "Amine 1": amine_1,
                "Amine 2": amine_2,
                "Additive 3": additive_3,
                "Organic (%)": round(float(organic), 2),
                "N (mmol/g)": round(float(nitrogen), 2),
                "BET (m²/g)": round(float(bet), 1),
                "Pore vol (cm³/g)": round(float(pore_volume), 3),
                "Pore dia (nm)": round(float(pore_diameter), 2),
                "CO₂ (vol%)": round(float(co2_concentration), 2),
                "Temp (°C)": round(float(temperature), 1),
                "RH (%)": round(float(humidity), 1),
                "Flow (mL/min)": round(float(flow_rate), 1),
                "Time (min)": round(float(adsorption_time), 1),
                "Predicted (mmol/g)": round(prediction, 3),
                "Spread (1σ)": round(spread, 3) if np.isfinite(spread) else None,
                "90% low": round(low, 3) if np.isfinite(low) else None,
                "90% high": round(high, 3) if np.isfinite(high) else None,
            }
        )
        st.toast("Design added to the shortlist.")
    note_col.caption(
        "Shortlist designs are kept for this browser session. Download the CSV to "
        "keep or share them."
    )

    saved = st.session_state.get("saved_designs", [])
    if saved:
        st.markdown('<div class="shortlist-head">Candidate shortlist</div>', unsafe_allow_html=True)
        shortlist = pd.DataFrame(saved)
        display_columns = [
            "Design",
            "Support",
            "Amine 1",
            "Organic (%)",
            "N (mmol/g)",
            "CO₂ (vol%)",
            "Temp (°C)",
            "Predicted (mmol/g)",
            "Spread (1σ)",
        ]
        st.dataframe(
            shortlist[[column for column in display_columns if column in shortlist]],
            hide_index=True,
            width="stretch",
        )
        download_col, clear_col, _ = st.columns([1.1, 1.1, 2.8])
        download_col.download_button(
            "Download CSV",
            data=shortlist.to_csv(index=False).encode("utf-8"),
            file_name="co2_candidate_shortlist.csv",
            mime="text/csv",
            key="download_shortlist",
            width="stretch",
        )
        if clear_col.button("Clear shortlist", key="clear_shortlist", width="stretch"):
            st.session_state["saved_designs"] = []
            st.rerun()
        st.markdown(
            '<div class="shortlist-note">Each row stores the full design and the '
            "model estimate at the time it was saved.</div>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # 05 — What-if (optional)
    # ------------------------------------------------------------------
    with st.expander("What-if (optional): see how one input changes the result", expanded=False):
        st.markdown(
            '<div style="font-size:.82rem; color:var(--ink-soft); margin-bottom:.5rem;">'
            "Hold this design fixed and sweep one input across the central 90% of the "
            "training data. The filled marker is your current value.</div>",
            unsafe_allow_html=True,
        )

        selected_feature = st.selectbox(
            "Feature to vary",
            SENSITIVITY_FEATURES,
            index=0,
            format_func=pretty_label,
            key="in_sweep",
        )

        grid, curve = sensitivity_curve(model, features, selected_feature, dataset)
        if grid is not None:
            current_value = float(values[selected_feature])
            figure, axis = plt.subplots(figsize=(9.4, 3.9))
            axis.plot(grid, curve, color=RUST, linewidth=2.2, zorder=3)
            axis.fill_between(grid, curve, color=RUST, alpha=0.07, zorder=2)
            axis.axvline(current_value, color=INK_SOFT, linestyle=(0, (3, 3)), linewidth=1.1, zorder=1)
            axis.scatter(
                [current_value],
                [prediction],
                s=46,
                color=RUST,
                edgecolor=CARD,
                linewidth=1.6,
                zorder=5,
            )
            axis.set_xlabel(pretty_label(selected_feature), fontsize=9.5)
            axis.set_ylabel("Predicted capacity (mmol/g)", fontsize=9.5)
            axis.set_title(f"Sensitivity to {pretty_label(selected_feature)}", fontsize=11, loc="left")
            style_axes(axis)
            figure.tight_layout()
            st.pyplot(figure, width="stretch")
            plt.close(figure)

            delta = float(curve[-1] - curve[0])
            st.caption(
                f"Across the central 90% of the training data, varying "
                f"{pretty_label(selected_feature)} changes the prediction by "
                f"**{delta:+.2f} mmol/g**."
            )
        else:
            st.info("Not enough variation in this feature to build a sensitivity curve.")


def render_insights_tab(metadata, dataset):
    missing = [
        path.name
        for path in [IMPORTANCE_PATH, COMPARISON_PATH]
        if not path.exists()
    ]
    if missing:
        st.info(
            "Model insight files are missing: "
            + ", ".join(missing)
            + ". Run `./run.sh` (or the Backend tab in the local build) to rebuild them."
        )
        return

    st.markdown('<div class="section-title">What drives the prediction?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Global feature importance from the tuned Random Forest. '
        "One-hot categories are aggregated back to their parent feature.</div>",
        unsafe_allow_html=True,
    )

    token = cache_token()
    importance_frame = load_importance(token)
    importance = importance_frame.head(14).iloc[::-1]
    top_threshold = importance_frame["Importance_Percent"].nlargest(5).min()
    colors = [RUST if value >= top_threshold else SAND for value in importance["Importance_Percent"]]
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    bars = axis.barh(
        [chart_label(feature) for feature in importance["Feature"]],
        importance["Importance_Percent"],
        color=colors,
        height=0.62,
    )
    for bar, value in zip(bars, importance["Importance_Percent"]):
        axis.text(
            value + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontsize=7.5,
            color=MUTED,
        )
    axis.set_xlabel("Share of total importance (%)", fontsize=9.5)
    axis.set_title("Global feature importance", fontsize=11, loc="left")
    axis.set_xlim(0, float(importance["Importance_Percent"].max()) * 1.18)
    style_axes(axis)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    top = importance_frame.head(3)
    st.markdown(
        f'<div class="callout"><b>Top three drivers:</b> '
        f"{chart_label(top.iloc[0]['Feature'])} ({top.iloc[0]['Importance_Percent']:.1f}%), "
        f"{chart_label(top.iloc[1]['Feature'])} ({top.iloc[1]['Importance_Percent']:.1f}%), "
        f"{chart_label(top.iloc[2]['Feature'])} ({top.iloc[2]['Importance_Percent']:.1f}%). "
        "Organic and nitrogen content represent amine loading; pore volume and pore "
        "diameter control how easily CO₂ reaches those sites.</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Test-set diagnostics</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-sub">The test set contains {metadata.get("test_rows", 0):,} '
        "experiments that were never used for fitting or hyperparameter selection.</div>",
        unsafe_allow_html=True,
    )

    parity_col, residual_col = st.columns(2)
    parity_path = PLOTS_DIR / "04_parity_plot.png"
    residual_path = PLOTS_DIR / "05_residuals.png"
    if parity_path.exists():
        parity_col.image(str(parity_path), caption="Parity plot — predicted vs actual capacity", width="stretch")
    else:
        parity_col.info("Parity plot not found. Run the pipeline first.")
    if residual_path.exists():
        residual_col.image(str(residual_path), caption="Residual plot — error vs predicted capacity", width="stretch")
    else:
        residual_col.info("Residual plot not found. Run the pipeline first.")

    st.markdown('<div class="section-title">Baseline vs optimised model</div>', unsafe_allow_html=True)
    comparison = load_comparison(token)
    test_rows = comparison[comparison["Split"] == "Test"].copy()
    baseline_row = test_rows[test_rows["Model"].str.contains("Ridge", case=False)].iloc[0]
    display = test_rows[["Model", "R2", "RMSE", "MAE"]].rename(
        columns={"R2": "R²", "RMSE": "RMSE (mmol/g)", "MAE": "MAE (mmol/g)"}
    )
    st.dataframe(
        display.style.format({"R²": "{:.4f}", "RMSE (mmol/g)": "{:.4f}", "MAE (mmol/g)": "{:.4f}"}),
        hide_index=True,
        width="stretch",
    )

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for axis, metric, title in zip(
        axes,
        ["R2", "RMSE"],
        ["Test R² · higher is better", "Test RMSE · lower is better"],
    ):
        bars = axis.bar(
            test_rows["Model"],
            test_rows[metric],
            color=[RUST if "optimised" in name.lower() else SAND for name in test_rows["Model"]],
            width=0.55,
        )
        for bar, value in zip(bars, test_rows[metric]):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK_SOFT,
            )
        axis.set_title(title, fontsize=10, loc="left")
        axis.tick_params(axis="x", rotation=12, labelsize=8)
        style_axes(axis)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    st.markdown(
        f'<div class="callout"><b>Quantitative improvement:</b> the optimised forest '
        f"raises test R² from <b>{baseline_row['R2']:.4f}</b> (Ridge baseline) to "
        f"<b>{metadata['test_metrics']['R2']:.4f}</b> and lowers RMSE from "
        f"<b>{baseline_row['RMSE']:.4f}</b> to "
        f"<b>{metadata['test_metrics']['RMSE']:.4f} mmol/g</b>. The 5-fold CV RMSE "
        f"falls from <b>{metadata['cv_rmse_ridge']:.4f}</b> to "
        f"<b>{metadata['cv_rmse_optimised']:.4f} mmol/g</b>.</div>",
        unsafe_allow_html=True,
    )


def render_method_tab(metadata, dataset):
    st.markdown('<div class="section-title">Dataset and modelling method</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">A literature-mined dataset of amine-functionalised '
        "solid sorbents for post-combustion CO₂ capture.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="stat-strip three">
            <div class="stat"><span class="stat-label">Raw experiments</span><span class="stat-value">1,336</span></div>
            <div class="stat"><span class="stat-label">Used after cleaning</span><span class="stat-value">{metadata['train_rows'] + metadata['test_rows']:,}</span></div>
            <div class="stat"><span class="stat-label">Input features</span><span class="stat-value">{len(metadata['feature_columns'])}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Preprocessing strategy")
    st.markdown(
        """
- **Target:** `CO2 Capacity (mmol/g)`, a continuous regression target.
- **Cleaning:** `"-"` values converted to missing, 2 exact duplicates removed,
  1 row with a missing target removed.
- **Leakage audit:** `Amine Efficiency` (derived from the target), saturation
  times, heat of adsorption, stability/cycling columns and `DOI` were removed
  before modelling.
- **Imputation:** median for numeric features and mode for categorical
  features, fitted on the training set only.
- **Scaling:** `StandardScaler` for the Ridge baseline; the tree model is
  scale-invariant but uses the same pipeline for a fair comparison.
- **Encoding:** one-hot encoding with `drop="first"` and
  `handle_unknown="ignore"`.
- **Split:** 80/20 train/test (`random_state=42`), with 5-fold
  cross-validation inside the training set.
- **Outliers:** audited with the IQR rule but retained because they represent
  genuine material and process diversity, not measurement noise.
        """
    )

    st.markdown("### Leakage audit")
    leakage = pd.DataFrame(
        [
            ("DOI", "Literature identifier — memorisation, not a physical input."),
            ("Amine Efficiency", "Derived from capacity and N content — direct target leakage."),
            ("Time to half / 90% saturation", "Post-adsorption kinetic outcomes."),
            ("Heat of adsorption", "96.9% missing and a measured outcome."),
            ("Weight / capacity loss stability", "96.0% / 83.8% missing and post-cycling outcomes."),
            ("Desorption temperature, cycle number", "Regeneration conditions, not adsorption inputs."),
        ],
        columns=["Removed column", "Reason"],
    )
    st.dataframe(leakage, hide_index=True, width="stretch")

    st.markdown("### Model card")
    params = metadata.get("best_params", {})
    n_trees = params.get("model__n_estimators", "—")
    selected_params = (
        ", ".join(
            f"`{key.replace('model__', '')}={value}`"
            for key, value in params.items()
        )
        or "not recorded"
    )
    card_left, card_right = st.columns(2)
    with card_left:
        st.markdown(
            f"""
- **Model:** Random Forest Regressor ({n_trees} trees)
- **Tuning:** `RandomizedSearchCV`, 3-fold CV, negative RMSE
- **Selected parameters:** {selected_params}
- **Training rows:** {metadata['train_rows']:,}
- **Test rows:** {metadata['test_rows']:,}
            """
        )
    with card_right:
        st.markdown(
            f"""
- **Test R²:** {metadata['test_metrics']['R2']:.4f}
- **Test RMSE:** {metadata['test_metrics']['RMSE']:.4f} mmol/g
- **Test MAE:** {metadata['test_metrics']['MAE']:.4f} mmol/g
- **CV RMSE (optimised):** {metadata['cv_rmse_optimised']:.4f} mmol/g
- **CV RMSE (Ridge):** {metadata['cv_rmse_ridge']:.4f} mmol/g
            """
        )

    st.markdown("### Physical interpretation")
    st.markdown(
        """
1. **Organic and nitrogen content dominate.** They measure amine loading and
   the density of CO₂-reactive nitrogen sites. More sites raise capacity until
   steric crowding or pore blocking limits accessibility.
2. **Pore volume and pore diameter are the next controls.** They govern CO₂
   diffusion into the support and whether grafted amines are reachable.
3. **CO₂ concentration raises capacity** by increasing the partial-pressure
   driving force.
4. **Temperature is confounded in this literature dataset.** The model shows a
   weak positive marginal trend, opposite to the exothermic equilibrium
   expectation, because high-temperature tests used different sorbents. It
   should not be read as a causal temperature effect.
5. **The Ridge → forest gap** shows that capacity is strongly non-linear in the
   formulation and process descriptors.
        """
    )


def render_about_tab(metadata):
    st.markdown('<div class="section-title">About this tool</div>', unsafe_allow_html=True)
    st.markdown(
        """
This dashboard is the Stage 3 front-end for the ChE442 end-to-end machine
learning project. It loads the trained model and artefacts produced by
`co2_capture_ml_pipeline.py`; the backend script is not modified by the app.

**What the model does:** predicts equilibrium CO₂ capacity (mmol/g) for
amine-functionalised solid sorbents from 21 formulation and process features.

**What it does not do:** it is not a substitute for synthesis, characterisation
or breakthrough testing. It is a screening tool for ranking candidate
formulations before experimental work.
        """
    )

    st.markdown("### Responsible use")
    st.markdown(
        """
- Predictions are valid for **interpolation** inside the training ranges.
- The dataset combines 52 independent studies, so batch effects and unreported
  variables remain.
- Feature importance is **predictive, not causal**.
- The tree spread is an ensemble diagnostic, not a calibrated confidence
  interval.
- Always confirm promising candidates experimentally.
        """
    )

    st.markdown("### Reproducibility")
    st.code(
        "# Train / refresh the backend model\n"
        "./run.sh\n\n"
        "# Hosted interface (saved artefacts, no training controls)\n"
        "./run_app.sh\n\n"
        "# Local interface with the Backend tab\n"
        "./run_app.sh local",
        language="bash",
    )
    st.caption(
        "Runs fully offline: the dataset, model artefacts and fonts are local, "
        "and Streamlit telemetry is disabled."
    )
    st.caption(
        f"Model: tuned Random Forest · Test R² = {metadata['test_metrics']['R2']:.3f} · "
        f"RMSE = {metadata['test_metrics']['RMSE']:.3f} mmol/g"
    )
    st.caption(
        f"Version {APP_VERSION} · cross-platform installer included "
        "(install.bat / install.command / install.sh)."
    )


# ---------------------------------------------------------------------------
# 3D visuals (optional)
# ---------------------------------------------------------------------------
PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "sendDataToCloud",
        "lasso2d",
        "select2d",
        "autoScale2d",
        "toggleSpikelines",
    ],
}


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _display_number(value, fmt="{:.2f}", fallback="—"):
    return fmt.format(value) if _finite(value) else fallback


def _hashable_row(base_row):
    values = []
    for value in base_row.iloc[0].tolist():
        if isinstance(value, (np.integer, int)):
            values.append(int(value))
        elif isinstance(value, (np.floating, float)):
            values.append(float(value))
        else:
            values.append(str(value))
    return tuple(values)


def studio_design_row(model, metadata, dataset):
    """Return the current Predict-tab design, or a representative real row."""
    feature_columns = list(metadata["feature_columns"])
    stored = st.session_state.get("studio_design_row")
    if stored:
        row = {column: stored.get(column) for column in feature_columns}
        complete = all(
            value is not None and not (isinstance(value, float) and not np.isfinite(value))
            for value in row.values()
        )
        if complete:
            return pd.DataFrame([row]), True

    frame = viz3d.prepare_dataset(dataset, metadata)
    usable = frame.dropna(subset=feature_columns + [TARGET])
    if usable.empty:
        raise ValueError("No complete dataset row is available for the studio.")
    median = float(usable[TARGET].median())
    row = usable.iloc[(usable[TARGET] - median).abs().argsort()[:1]][
        feature_columns
    ].reset_index(drop=True)
    return row, False


def render_studio_chips(base_row, prediction):
    row = base_row.iloc[0]
    chips = [
        ("Support", str(row.get("Support", "—"))),
        ("Amine", str(row.get("Amine 1 or Additive 1", "—"))),
        ("Organic", f"{float(row.get('Organic Content on Adsorbent Basis (%)', np.nan)):.1f} %"),
        ("CO₂", f"{float(row.get('CO2 Concentration (vol%)', np.nan)):.1f} vol%"),
        ("Temperature", f"{float(row.get('Adsorption Temperature (℃)', np.nan)):.0f} °C"),
        ("Model estimate", f"{prediction:.2f} mmol/g"),
    ]
    markup = "".join(
        f'<div class="studio-chip"><span>{label}</span><strong>{value}</strong></div>'
        for label, value in chips
    )
    st.markdown(f'<div class="studio-chip-row">{markup}</div>', unsafe_allow_html=True)


def render_response_view(model, metadata, dataset, base_row, prediction, theme_name, token):
    st.markdown('<div class="studio-title">3D response surface</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="studio-sub">Two numeric features move; every other formulation and '
        "process value stays fixed at the current Predict-tab design. The grid covers the "
        "central 90% of each feature's training range, so it is an interpolation view.</div>",
        unsafe_allow_html=True,
    )

    default_x = "Organic Content on Adsorbent Basis (%)"
    default_y = "CO2 Concentration (vol%)"
    x_index = SENSITIVITY_FEATURES.index(default_x) if default_x in SENSITIVITY_FEATURES else 0
    y_index = SENSITIVITY_FEATURES.index(default_y) if default_y in SENSITIVITY_FEATURES else 1

    col_x, col_y, col_p = st.columns([1.25, 1.25, 0.9])
    x_feature = col_x.selectbox(
        "Horizontal axis",
        SENSITIVITY_FEATURES,
        index=x_index,
        format_func=pretty_label,
        key="studio_surface_x",
    )
    y_feature = col_y.selectbox(
        "Depth axis",
        SENSITIVITY_FEATURES,
        index=y_index,
        format_func=pretty_label,
        key="studio_surface_y",
    )
    points = col_p.slider(
        "Grid resolution",
        18,
        48,
        30,
        2,
        key="studio_surface_points",
        help="Higher resolution makes a smoother surface but takes slightly longer.",
    )

    if x_feature == y_feature:
        st.warning(
            "Choose two different features. The second axis was switched to "
            + pretty_label(next(feature for feature in SENSITIVITY_FEATURES if feature != x_feature))
            + "."
        )
        y_feature = next(feature for feature in SENSITIVITY_FEATURES if feature != x_feature)

    with st.spinner("Predicting the surface …"):
        surface = viz3d.response_surface(
            model, base_row, dataset, x_feature, y_feature, points=points
        )
    figure = viz3d.response_surface_figure(
        surface,
        theme_name,
        pretty_label(x_feature),
        pretty_label(y_feature),
    )
    st.plotly_chart(
        figure,
        use_container_width=True,
        theme=None,
        config=PLOTLY_CONFIG,
        key=f"studio_surface_chart_{token}_{theme_name}",
    )

    z = surface["z"]
    best_i, best_j = np.unravel_index(np.nanargmax(z), z.shape)
    best_value = float(z[best_i, best_j])
    st.caption(
        f"Highest point on this slice: **{best_value:.3f} mmol/g** at "
        f"{pretty_label(x_feature)} = {surface['x'][best_j]:.3g} and "
        f"{pretty_label(y_feature)} = {surface['y'][best_i]:.3g}. "
        f"The current design is the diamond marker at **{surface['current_z']:.3f} mmol/g**."
    )

    download_col, note_col = st.columns([1.1, 3.0])
    download_col.download_button(
        "Download surface grid (CSV)",
        data=viz3d.surface_csv(surface),
        file_name="co2_response_surface.csv",
        mime="text/csv",
        key=f"studio_surface_csv_{token}",
        width="stretch",
    )
    note_col.caption(
        "The CSV stores the exact grid used for the chart: both feature values and the "
        "forest prediction at every node."
    )

    if not (
        surface["x_range"][0] <= surface["current_x"] <= surface["x_range"][1]
        and surface["y_range"][0] <= surface["current_y"] <= surface["y_range"][1]
    ):
        st.info(
            "The current design sits outside the central 90% window shown here. "
            "The marker is still plotted so you can see how far it is from the dense "
            "part of the training data."
        )


def render_design_space_view(metadata, dataset, base_row, theme_name, token):
    st.markdown('<div class="studio-title">3D design-space map</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="studio-sub">Principal-component projection of every complete measured '
        "design in the dataset, coloured by measured capacity. Nearby points are not "
        "necessarily similar in every physical property; the axes are statistical, not "
        "laboratory coordinates.</div>",
        unsafe_allow_html=True,
    )

    col_n, col_note = st.columns([0.9, 3.1])
    n_neighbours = col_n.slider(
        "Nearest designs",
        3,
        10,
        5,
        1,
        key="studio_pca_neighbours",
        help="How many measured experiments to list around the current design.",
    )
    col_note.caption(
        "The map is built from the same encoded features the model uses. A short "
        "distance means the design is close to measured evidence, not that it is "
        "guaranteed to behave the same way."
    )

    try:
        space = cached_design_space(
            cache_token(), _hashable_row(base_row), int(n_neighbours)
        )
    except Exception as exc:
        st.error("The design space could not be built from the current dataset.")
        st.exception(exc)
        return

    figure = viz3d.design_space_figure(
        space, theme_name, capacity_label="Measured capacity"
    )
    st.plotly_chart(
        figure,
        use_container_width=True,
        theme=None,
        config=PLOTLY_CONFIG,
        key=f"studio_pca_chart_{token}_{theme_name}",
    )

    explained = space["explained"]
    total = float(np.sum(explained)) * 100.0
    nearest = float(space["neighbours"]["Distance"].iloc[0])
    neighbours = space["neighbours"]
    measured = neighbours[TARGET] if TARGET in neighbours else pd.Series(dtype=float)

    metric_cols = st.columns(3)
    metric_cols[0].metric(
        "Variance captured",
        f"{total:.1f} %",
        help="Share of the encoded-feature variance kept by the three plotted components.",
    )
    metric_cols[1].metric(
        "Nearest design distance",
        f"{nearest:.2f}",
        help="Euclidean distance in the 3-component projection. Lower is closer to measured evidence.",
    )
    if not measured.empty:
        metric_cols[2].metric(
            "Neighbour mean capacity",
            f"{measured.mean():.2f} mmol/g",
            help=f"Mean measured capacity of the {len(measured)} nearest experiments.",
        )

    st.markdown('<div class="studio-minihead">Nearest measured experiments</div>', unsafe_allow_html=True)
    table = neighbours.rename(
        columns={
            "Organic Content on Adsorbent Basis (%)": "Organic (%)",
            "CO2 Concentration (vol%)": "CO₂ (vol%)",
            "Adsorption Temperature (℃)": "Temp (°C)",
            TARGET: "Measured capacity (mmol/g)",
            "Distance": "PCA distance",
        }
    )
    st.dataframe(
        table.style.format(
            {
                "Organic (%)": "{:.1f}",
                "CO₂ (vol%)": "{:.1f}",
                "Temp (°C)": "{:.0f}",
                "Measured capacity (mmol/g)": "{:.3f}",
                "PCA distance": "{:.3f}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Current design estimate: **{space['current_prediction']:.3f} mmol/g**. "
        "The measured values beside it are real dataset entries; they are shown for "
        "context, not as validation of the current prediction."
    )


def render_packed_bed_view(model, metadata, dataset, base_row, theme_name, token):
    st.markdown('<div class="studio-title">Packed-bed breakthrough simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="studio-sub">A one-dimensional isothermal bed: first-order upwind gas '
        "advection, a Langmuir isotherm anchored to the model's equilibrium capacity, and "
        "linear-driving-force uptake. Ergun and Wen–Yu checks flag operating points where "
        "the packed-bed assumptions stop being credible.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="studio-callout">Screening estimate. This is not a measured breakthrough '
        "curve. Confirm the design with a real column and gas analyser.</div>",
        unsafe_allow_html=True,
    )

    row = base_row.iloc[0]
    # The brief targets 10–15 vol% flue gas and 25–50 °C adsorption. If the
    # Predict-tab design sits outside that window (for example a pure-CO2
    # isotherm), start from the nearest credible flue-gas condition instead of
    # inheriting an unrealistic default.
    co2_default = clamp(float(row.get("CO2 Concentration (vol%)", 10.0)), 1.0, 15.0)
    temp_default = clamp(float(row.get("Adsorption Temperature (℃)", 40.0)), 20.0, 60.0)

    st.caption("New here? Leave the settings as they are and just read the results below.")
    c6, c7, c8 = st.columns(3)
    feed_pct = c6.slider(
        "Feed CO₂ (vol%)", 1.0, 30.0, round(co2_default, 1), 0.5, key="bed_feed"
    )
    flow_ml_min = c7.slider("Feed flow (mL/min)", 20, 500, 100, 10, key="bed_flow")
    temperature_c = c8.slider(
        "Bed temperature (°C)", 15.0, 80.0, round(temp_default, 1), 1.0, key="bed_temp"
    )
    st.caption(
        "Defaults match the project brief (10–15 vol% flue gas, 25–50 °C). "
        "Only change these if you know what you want to test."
    )

    with st.expander("Advanced column settings (optional)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        length_cm = c1.slider("Bed length (cm)", 5.0, 100.0, 30.0, 1.0, key="bed_length")
        diameter_cm = c2.slider("Bed diameter (cm)", 0.5, 10.0, 2.5, 0.1, key="bed_diameter")
        particle_mm = c3.slider("Particle diameter (mm)", 0.2, 3.0, 0.8, 0.1, key="bed_particle")
        porosity = c4.slider("Bed porosity (−)", 0.30, 0.55, 0.40, 0.01, key="bed_porosity")
        c5, _c6b = st.columns([1, 3])
        density = c5.slider("Particle density (kg/m³)", 700, 1500, 1100, 25, key="bed_density")

    with st.expander("Kinetics, regeneration and dry-ice assumptions", expanded=False):
        k1, k2, k3, k4 = st.columns(4)
        k_ldf = k1.slider(
            "LDF coefficient k (s⁻¹)",
            0.001,
            0.050,
            0.005,
            0.001,
            format="%.3f",
            key="bed_kldf",
            help="Lumped mass-transfer coefficient. Higher values sharpen the front.",
        )
        pressure_bar = k2.slider("Bed pressure (bar)", 0.5, 3.0, 1.0, 0.1, key="bed_pressure")
        regen_temp_c = k3.slider(
            "Regeneration temperature (°C)", 70.0, 140.0, 100.0, 1.0, key="bed_regen_temp"
        )
        heat_recovery = k4.slider(
            "Heat recovery (%)", 0.0, 80.0, 0.0, 5.0, key="bed_recovery"
        )
        k5, k6 = st.columns(2)
        heat_adsorption = k5.slider(
            "Heat of adsorption (kJ/mol)", 40.0, 120.0, 70.0, 1.0, key="bed_heat_ads"
        )
        dry_ice_kwh = k6.slider(
            "Dry-ice electricity assumption (kWh/kg)",
            0.10,
            1.00,
            0.40,
            0.05,
            key="bed_dryice",
            help="Editable assumption for compression, expansion and freezing. Replace with your measured value when available.",
        )

    conditioned = base_row.copy()
    conditioned["CO2 Concentration (vol%)"] = float(feed_pct)
    conditioned["Adsorption Temperature (℃)"] = float(temperature_c)
    q_eq = float(model.predict(conditioned)[0])

    params = {
        "length_cm": float(length_cm),
        "diameter_cm": float(diameter_cm),
        "particle_mm": float(particle_mm),
        "porosity": float(porosity),
        "particle_density": float(density),
        "feed_co2_pct": float(feed_pct),
        "flow_ml_min": float(flow_ml_min),
        "temperature_c": float(temperature_c),
        "pressure_bar": float(pressure_bar),
        "q_eq_mmol_g": q_eq,
        "k_ldf_s": float(k_ldf),
        "regen_temp_c": float(regen_temp_c),
        "heat_recovery_pct": float(heat_recovery),
        "dry_ice_kwh_kg": float(dry_ice_kwh),
        "heat_of_adsorption_kj_mol": float(heat_adsorption),
    }
    with st.spinner("Solving the packed-bed balance …"):
        simulation = cached_column_simulation(cache_token(), params)
    metrics = simulation["metrics"]

    st.markdown(
        f'<div class="studio-minihead">Equilibrium capacity at these conditions · '
        f'{q_eq:.2f} mmol/g <span>from the trained model, not from the column model</span></div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sorbent mass", f"{metrics['mass_sorbent_g']:.0f} g")
    m2.metric(
        "5% breakthrough",
        f"{metrics['breakthrough_min']:.1f} min" if metrics["reached_breakthrough"] else "not reached",
    )
    m3.metric(
        "95% saturation",
        f"{metrics['saturation_min']:.1f} min" if metrics["reached_saturation"] else "not reached",
    )
    m4.metric(
        "CO₂ captured per cycle",
        f"{metrics['co2_per_cycle_g']:.2f} g",
        help="CO₂ held at 5% breakthrough, calculated from the bed-average loading and sorbent mass.",
    )

    with st.expander("More details (optional)", expanded=False):
        m5, m6, m7, m8 = st.columns(4)
        m5.metric(
            "Capacity used",
            f"{100.0 * metrics['utilisation']:.0f} %",
            help="Bed-average loading at breakthrough divided by the equilibrium capacity. Low values mean a broad mass-transfer zone.",
        )
        m6.metric(
            "Loading at breakthrough",
            f"{metrics['q_bt_mmol_g']:.2f} mmol/g",
            help="Bed-average loading when the outlet first reaches 5% of the feed concentration.",
        )
        m7.metric(
            "Ergun pressure drop",
            f"{metrics['pressure_drop_pa']:.0f} Pa",
            delta=f"{metrics['pressure_drop_pct']:.1f} % of inlet",
        )
        m8.metric(
            "u / uₘf",
            f"{metrics['u_ratio']:.3f}",
            help="Superficial velocity divided by the Wen–Yu minimum-fluidisation velocity. Values near or above 1 invalidate a packed-bed model.",
        )

        m9, m10, m11, m12 = st.columns(4)
        m9.metric("Dry ice per cycle", f"{1000.0 * metrics['dry_ice_per_cycle_kg']:.1f} g")
        m10.metric(
            "Capture energy",
            f"{metrics['capture_energy_kj_kg'] / 3600.0:.2f} kWh/kg",
            help="Sensible heating plus heat of desorption, after the chosen heat recovery, divided by CO₂ captured.",
        )
        m11.metric(
            "Total energy",
            f"{metrics['total_energy_kj_kg'] / 3600.0:.2f} kWh/kg",
            help="Capture energy plus the editable dry-ice electricity assumption.",
        )
        m12.metric(
            "Simulated window",
            f"{metrics['simulated_minutes']:.0f} min",
            help="The solver stops after twice the stoichiometric time, clipped to 10 min–12 h.",
        )

    st.caption(
        f"Numerical mass balance: CO₂ captured plus CO₂ leaving the bed differs from "
        f"the CO₂ fed by **{abs(metrics['mass_balance_pct']):.2f}%** over the run. "
        "This is the solver's own conservation check."
    )

    warnings = []
    if metrics["u_ratio"] >= 1.0:
        warnings.append(
            "The superficial velocity exceeds the Wen–Yu minimum-fluidisation velocity. "
            "The bed would fluidise, so the packed-bed pressure-drop and breakthrough "
            "results are not physically valid at this flow."
        )
    elif metrics["u_ratio"] > 0.7:
        warnings.append(
            f"The superficial velocity is {metrics['u_ratio']:.2f} times the minimum-"
            "fluidisation velocity. The bed is close to fluidising; treat the result cautiously."
        )
    if metrics["pressure_drop_pct"] > 10.0:
        warnings.append(
            f"The Ergun pressure drop is {metrics['pressure_drop_pct']:.1f}% of the inlet "
            "pressure. The constant-pressure assumption is weak."
        )
    if not metrics["reached_breakthrough"]:
        warnings.append(
            "The outlet did not reach 5% breakthrough inside the simulated window. "
            "Increase the window by raising the flow or shortening the bed, or read the "
            "loading curve directly."
        )
    if metrics["utilisation"] < 0.35 and metrics["reached_breakthrough"]:
        warnings.append(
            f"Only {100.0 * metrics['utilisation']:.0f}% of the equilibrium capacity is used "
            "at 5% breakthrough. The mass-transfer zone is broad: a longer bed or a larger "
            "LDF coefficient will sharpen the front."
        )
    for message in warnings:
        st.warning(message)

    snapshot_pct = st.slider(
        "Column snapshot",
        0,
        100,
        60,
        5,
        key="bed_snapshot",
        help="Choose a point in the simulated run for the 3D loading profile.",
    )
    snapshot_index = int(
        round(snapshot_pct / 100.0 * (len(simulation["q_profiles"]) - 1))
    )
    column_figure = viz3d.column_figure(
        simulation, theme_name, snapshot_index=snapshot_index
    )
    curve_figure = viz3d.breakthrough_curve_figure(simulation, theme_name)

    chart_left, chart_right = st.columns([1.05, 1.0])
    with chart_left:
        st.plotly_chart(
            column_figure,
            use_container_width=True,
            theme=None,
            config=PLOTLY_CONFIG,
            key=f"studio_column_3d_{token}_{theme_name}",
        )
        st.caption(
            f"Loading profile at t = {simulation['t_min'][snapshot_index]:.1f} min. "
            "The ring marks the axial position where the gas reaches 5% of the feed "
            "concentration."
        )
    with chart_right:
        st.plotly_chart(
            curve_figure,
            use_container_width=True,
            theme=None,
            config=PLOTLY_CONFIG,
            key=f"studio_breakthrough_{token}_{theme_name}",
        )
        st.caption(
            "Outlet concentration and bed-average loading on the same time axis. "
            "The dashed vertical line is the interpolated 5% breakthrough time."
        )

    with st.expander("Time–height concentration surface", expanded=False):
        surface_figure = viz3d.breakthrough_surface_figure(simulation, theme_name)
        st.plotly_chart(
            surface_figure,
            use_container_width=True,
            theme=None,
            config=PLOTLY_CONFIG,
            key=f"studio_breakthrough_surface_{token}_{theme_name}",
        )
        st.caption(
            "Each slice is the axial concentration profile at one instant. The ridge is "
            "the mass-transfer front travelling through the bed."
        )

    download_col, note_col = st.columns([1.1, 3.0])
    download_col.download_button(
        "Download breakthrough curve (CSV)",
        data=viz3d.simulation_csv(simulation),
        file_name="co2_breakthrough_curve.csv",
        mime="text/csv",
        key=f"studio_breakthrough_csv_{token}",
        width="stretch",
    )
    note_col.caption(
        "The CSV contains time, outlet C/C₀ and bed-average loading for the exact "
        "simulation shown above."
    )

    with st.expander("What this simulation assumes", expanded=False):
        st.markdown(
            """
- **Isothermal, one-dimensional bed.** Heat effects are ignored here; the regeneration
  tab treats the thermal side separately as a lumped model.
- **First-order upwind advection.** Numerical dispersion is present, so the predicted
  front is smoother than a high-resolution PDE solution.
- **Langmuir isotherm anchored to the ML capacity.** The saturation capacity is set to
  1.25 × the model estimate and the affinity constant is chosen so the isotherm passes
  through that estimate at the feed concentration.
- **Linear driving force (LDF) uptake.** A single lumped coefficient `k` represents
  diffusion and surface reaction. It is an editable screening value, not a fitted
  property of your specific batch.
- **Ergun pressure drop and Wen–Yu minimum fluidisation.** These are standard packed-bed
  correlations using the geometry above.
- **Energy.** Sensible heating uses a sorbent heat capacity of 1.0 kJ kg⁻¹ K⁻¹; the heat
  of adsorption is an editable assumption; dry-ice electricity is a separate editable
  assumption.
            """
        )
        st.caption(
            "Equations, symbols, limits and references are collected in `docs/SIMULATION.md`."
        )


def render_regeneration_view(model, base_row, theme_name, token):
    st.markdown('<div class="studio-title">Regeneration control</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="studio-sub">A lumped thermal model compares a PID heater against a '
        "constant-power open loop. Desorption is endothermic and follows an Arrhenius "
        "rate toward a temperature-dependent equilibrium loading. The purpose is to show "
        "why feedback matters when the heat loss changes.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="studio-callout">Control demonstration, not a heat-exchanger design. '
        "The bed is one thermal node and the controller output is clipped to the heater "
        "capacity.</div>",
        unsafe_allow_html=True,
    )

    row = base_row.iloc[0]
    q0 = float(model.predict(base_row)[0])
    temp_default = clamp(float(row.get("Adsorption Temperature (℃)", 40.0)), 15.0, 80.0)
    default_mass_g = np.pi * (0.025 ** 2) / 4.0 * 0.30 * (1.0 - 0.40) * 1100.0 * 1000.0

    st.caption("New here? Use the defaults. The main comparison is PID vs constant power.")
    c1, c2, c3 = st.columns(3)
    setpoint = c1.slider(
        "Regeneration setpoint (°C)", 70.0, 140.0, 100.0, 1.0, key="regen_setpoint"
    )
    initial_temp = c2.slider(
        "Initial bed temperature (°C)",
        15.0,
        80.0,
        round(temp_default, 1),
        1.0,
        key="regen_initial",
    )
    mass_g = c3.number_input(
        "Sorbent mass (g)",
        min_value=5.0,
        max_value=500.0,
        value=round(default_mass_g, 1),
        step=1.0,
        key="regen_mass",
        help="Default is the mass of a 30 cm × 2.5 cm bed at 40% porosity and 1100 kg/m³.",
    )

    with st.expander("Advanced heater settings (optional)", expanded=False):
        c4, c5, c6 = st.columns(3)
        heater_w = c4.slider("Heater capacity (W)", 50, 800, 350, 10, key="regen_heater")
        ua = c5.slider(
            "Heat-loss coefficient UA (W/K)", 0.5, 12.0, 2.5, 0.5, key="regen_ua"
        )
        open_loop_w = c6.slider(
            "Open-loop power (W)", 20, 700, 180, 10, key="regen_open_power"
        )

    with st.expander("Controller tuning and purge", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        kp = p1.slider("Kp (W/K)", 0.0, 25.0, 6.0, 0.5, key="regen_kp")
        ki = p2.slider("Ki (W/(K·s))", 0.0, 0.50, 0.05, 0.01, key="regen_ki")
        kd = p3.slider("Kd (W·s/K)", 0.0, 60.0, 20.0, 1.0, key="regen_kd")
        purge = p4.slider("N₂ purge (mL/min)", 0, 500, 0, 10, key="regen_purge")
        d1, d2, d3 = st.columns(3)
        heat_adsorption = d1.slider(
            "Heat of adsorption (kJ/mol)", 40.0, 120.0, 70.0, 1.0, key="regen_heat_ads"
        )
        duration = d2.slider("Run length (min)", 20, 120, 60, 5, key="regen_duration")
        disturbance = d3.checkbox(
            "Step increase in heat loss at 15 min",
            value=False,
            key="regen_disturbance",
            help="Tests whether each strategy holds the setpoint when UA rises by 80%.",
        )

    params = {
        "q0_mmol_g": q0,
        "mass_kg": float(mass_g) / 1000.0,
        "t_initial_c": float(initial_temp),
        "t_set_c": float(setpoint),
        "ua_w_k": float(ua),
        "heater_max_w": float(heater_w),
        "kp": float(kp),
        "ki": float(ki),
        "kd": float(kd),
        "open_loop_power_w": float(open_loop_w),
        "purge_n2_ml_min": float(purge),
        "heat_of_adsorption_kj_mol": float(heat_adsorption),
        "disturbance": bool(disturbance),
        "duration_min": float(duration),
    }
    with st.spinner("Running the PID and open-loop cases …"):
        result = cached_regeneration(cache_token(), params)

    pid = result["pid"]
    open_loop = result["open_loop"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "PID settling time",
        f"{pid['settling_min']:.1f} min" if _finite(pid["settling_min"]) else "not settled",
        help="First time the bed temperature stays within ±2 °C of the setpoint after 30 s.",
    )
    m2.metric(
        "PID overshoot",
        f"{pid['overshoot_c']:.1f} °C",
        help="Largest excursion above the setpoint.",
    )
    m3.metric(
        "PID energy",
        f"{pid['energy_kwh']:.3f} kWh",
        help="Electrical energy delivered by the heater over the run.",
    )
    m4.metric(
        "CO₂ desorbed (PID)",
        f"{pid['desorbed_pct_final']:.1f} %",
        help="Fraction of the initial CO₂ inventory released by the end of the run.",
    )

    comparison = pd.DataFrame(
        {
            "Metric": [
                "Settling time to ±2 °C (min)",
                "Peak overshoot (°C)",
                "Heater energy (kWh)",
                "CO₂ desorbed (% of initial)",
                "Average CO₂ purity (%)",
                "Final temperature (°C)",
                "Final loading (q/q₀)",
            ],
            "PID": [
                _display_number(pid["settling_min"], "{:.1f}"),
                _display_number(pid["overshoot_c"], "{:.1f}"),
                _display_number(pid["energy_kwh"], "{:.3f}"),
                _display_number(pid["desorbed_pct_final"], "{:.1f}"),
                _display_number(100.0 * pid["avg_purity"], "{:.1f}"),
                _display_number(pid["temperature"][-1], "{:.1f}"),
                _display_number(pid["loading"][-1], "{:.3f}"),
            ],
            "Open loop": [
                _display_number(open_loop["settling_min"], "{:.1f}"),
                _display_number(open_loop["overshoot_c"], "{:.1f}"),
                _display_number(open_loop["energy_kwh"], "{:.3f}"),
                _display_number(open_loop["desorbed_pct_final"], "{:.1f}"),
                _display_number(100.0 * open_loop["avg_purity"], "{:.1f}"),
                _display_number(open_loop["temperature"][-1], "{:.1f}"),
                _display_number(open_loop["loading"][-1], "{:.3f}"),
            ],
        }
    )
    st.markdown('<div class="studio-minihead">PID versus constant power</div>', unsafe_allow_html=True)
    st.dataframe(comparison, hide_index=True, width="stretch")

    control_figure = viz3d.control_figure(result, theme_name)
    st.plotly_chart(
        control_figure,
        use_container_width=True,
        theme=None,
        config=PLOTLY_CONFIG,
        key=f"studio_control_2d_{token}_{theme_name}",
    )

    phase_col, note_col = st.columns([1.35, 1.0])
    with phase_col:
        phase_figure = viz3d.control_phase_figure(result, theme_name)
        st.plotly_chart(
            phase_figure,
            use_container_width=True,
            theme=None,
            config=PLOTLY_CONFIG,
            key=f"studio_control_3d_{token}_{theme_name}",
        )
    with note_col:
        st.markdown('<div class="studio-minihead">Reading the phase portrait</div>', unsafe_allow_html=True)
        st.markdown(
            "Each trajectory traces temperature, fractional loading and heater power "
            "through the run. The PID path bends back toward the setpoint once the bed "
            "reaches temperature; the open-loop path is fixed by the constant power you "
            "chose."
        )
        if disturbance:
            st.info(
                "The heat-loss step at 15 min is active. Compare how much CO₂ each case "
                "still desorbs by the end of the run."
            )
        else:
            st.caption(
                "Enable the heat-loss step to see the feedback controller reject a "
                "disturbance that the open loop cannot see."
            )

    download_col, note_col = st.columns([1.1, 3.0])
    download_col.download_button(
        "Download control traces (CSV)",
        data=viz3d.control_csv(result),
        file_name="co2_regeneration_control.csv",
        mime="text/csv",
        key=f"studio_control_csv_{token}",
        width="stretch",
    )
    note_col.caption(
        "Both the PID and open-loop traces are exported at the same time points."
    )

    with st.expander("What this control model assumes", expanded=False):
        st.markdown(
            """
- **One thermal node.** The sorbent, column wall and hardware share a single
  temperature; there are no axial or radial gradients.
- **Arrhenius desorption.** The rate constant follows an Arrhenius law and the
  equilibrium loading falls as temperature rises, so the driving force changes during
  the run.
- **Endothermic desorption.** The heat of adsorption is subtracted from the heater
  input.
- **Clipped heater.** The controller can request no more than the stated heater
  capacity and cannot cool the bed actively.
- **No pressure swing.** Only thermal regeneration is represented.
            """
        )
        st.caption(
            "The default heat of adsorption is a literature-scale assumption; replace it "
            "with a value measured for your composite. See `docs/SIMULATION.md`."
        )


def render_studio_tab(model, metadata, dataset, theme_name):
    token = cache_token()
    st.markdown('<div class="section-title">3D visuals (optional)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Explore the model visually. Start with the <b>Response surface</b> '
        "— it shows how capacity changes when you move two inputs. The other views are optional "
        "advanced simulations.</div>",
        unsafe_allow_html=True,
    )

    if VIZ3D_IMPORT_ERROR is not None or viz3d is None:
        st.error(
            "The 3D visuals tab needs the `plotly` package, but it could not be imported."
        )
        st.code(
            "Install it in the same Python environment you use to run the app:\n\n"
            "  .venv/bin/python -m pip install plotly\n\n"
            "Then start the app with the project environment:\n\n"
            "  .venv/bin/streamlit run app.py\n",
            language="bash",
        )
        st.caption(
            f"Import error: {VIZ3D_IMPORT_ERROR}. "
            "If you opened the app with a different `.venv` (for example `../.venv`), "
            "use the project's own `.venv` or run `./setup/install.sh`."
        )
        return

    try:
        base_row, from_predict = studio_design_row(model, metadata, dataset)
    except Exception as exc:
        st.error("The studio could not prepare a design row from the dataset.")
        st.exception(exc)
        return

    if not from_predict:
        st.info(
            "No Predict-tab design is available yet, so the studio is using the dataset "
            "row closest to the median measured capacity. Open the Predict tab and set a "
            "design to drive these views from your own inputs."
        )

    prediction = float(model.predict(base_row)[0])
    render_studio_chips(base_row, prediction)

    view = st.segmented_control(
        "Studio view",
        ["Response surface", "Design space", "Packed bed", "Regeneration control"],
        default="Response surface",
        key="studio_view",
        label_visibility="collapsed",
    )
    view = view or "Response surface"

    if view == "Response surface":
        render_response_view(
            model, metadata, dataset, base_row, prediction, theme_name, token
        )
    elif view == "Design space":
        render_design_space_view(metadata, dataset, base_row, theme_name, token)
    elif view == "Packed bed":
        render_packed_bed_view(
            model, metadata, dataset, base_row, theme_name, token
        )
    else:
        render_regeneration_view(model, base_row, theme_name, token)

    st.markdown(
        '<div class="studio-footnote">All studio outputs are screening estimates. '
        "They are useful for ranking and for asking better experimental questions; they "
        "are not a substitute for synthesis, characterisation or a measured breakthrough "
        "curve.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(dev=False):
    st.set_page_config(
        page_title="CO₂ capture capacity · ChE442",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    theme_name = st.session_state.get("theme", "light")
    if FONT_CSS:
        st.markdown(f"<style>{FONT_CSS}</style>", unsafe_allow_html=True)
    st.markdown(build_css(theme_name), unsafe_allow_html=True)
    apply_matplotlib_theme(theme_name)

    missing = [path.name for path in [MODEL_PATH, META_PATH] if not path.exists()]
    if missing:
        if dev:
            st.error(
                "The trained model artefacts are missing: "
                + ", ".join(missing)
                + ". Run the backend pipeline first."
            )
            if st.button("Train the model now", type="primary"):
                with st.spinner("Running the backend pipeline. This takes a few minutes …"):
                    returncode, log = run_pipeline()
                st.session_state["train_log"] = log
                if returncode == 0:
                    st.success("Training finished. Reloading the app …")
                    clear_artefact_caches()
                    st.rerun()
                else:
                    st.error("Training failed. See the complete log below.")
                    st.code(log, language="text")
        else:
            st.error(
                "This hosted build is missing its trained artefacts: "
                + ", ".join(missing)
                + ". It ships read-only and cannot train on the server."
            )
            st.markdown(
                "Train the model on your own machine, then commit the refreshed "
                "`outputs/` folder and redeploy. The local app has a Backend tab "
                "that does this in one click."
            )
            st.code(
                "# 1. Train and check locally\n"
                "./run.sh\n"
                "./run_app.sh local\n\n"
                "# 2. Commit the refreshed artefacts and push\n"
                "git add outputs\n"
                'git commit -m "Refresh model artefacts"\n'
                "git push",
                language="bash",
            )
        st.stop()

    token = cache_token()
    try:
        model = load_model(token)
        metadata = load_metadata(token)
    except Exception as exc:
        st.error(
            "The saved model could not be loaded. The artefacts may be missing, "
            "corrupt, or built with an incompatible scikit-learn version."
        )
        if dev:
            st.exception(exc)
        else:
            st.caption(
                "Reinstall the app or replace the outputs/ folder with a fresh "
                "set of artefacts from the project."
            )
        st.stop()

    try:
        dataset = load_dataset(token)
    except Exception as exc:
        st.error("The dataset could not be read.")
        if dev:
            st.exception(exc)
        st.stop()
    if dataset is None:
        st.error(
            "The dataset could not be found. Place `dataset.csv` next to this app "
            "or keep the original `Data set for ML proj/dataset.xlsx` folder."
        )
        st.stop()

    render_masthead(metadata)
    render_stats(metadata)
    render_sidebar(metadata, dev=dev)

    simple_mode = st.session_state.get("simple_mode", True)

    if simple_mode:
        if dev:
            predict_tab, about_tab, backend_tab = st.tabs(
                ["Predict", "About", "Backend"]
            )
        else:
            predict_tab, about_tab = st.tabs(["Predict", "About"])
            backend_tab = None
        studio_tab = None
        insights_tab = None
        method_tab = None
    else:
        if dev:
            predict_tab, studio_tab, insights_tab, method_tab, about_tab, backend_tab = st.tabs(
                ["Predict", "3D visuals (optional)", "Model insights", "Data & method", "About", "Backend"]
            )
        else:
            predict_tab, studio_tab, insights_tab, method_tab, about_tab = st.tabs(
                ["Predict", "3D visuals (optional)", "Model insights", "Data & method", "About"]
            )
            backend_tab = None

    with predict_tab:
        render_predict_tab(model, metadata, dataset)
    if studio_tab is not None:
        with studio_tab:
            render_studio_tab(model, metadata, dataset, theme_name)
    if insights_tab is not None:
        with insights_tab:
            render_insights_tab(metadata, dataset)
    if method_tab is not None:
        with method_tab:
            render_method_tab(metadata, dataset)
    with about_tab:
        render_about_tab(metadata)
    if backend_tab is not None:
        with backend_tab:
            render_backend_tab(metadata)

    build_note = "Local build · retraining enabled" if dev else "Hosted build"
    st.markdown(
        '<div style="border-top:1px solid var(--rule); margin:2.5rem 0 .8rem;"></div>'
        '<div style="font-family:var(--font-sans); font-size:.63rem; letter-spacing:.08em; '
        'text-transform:uppercase; color:var(--muted);">ChE442 · End-to-end machine learning project · '
        f"v{APP_VERSION} · {build_note} · Offline-ready · "
        "Predictions are screening estimates, not experimental measurements.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
