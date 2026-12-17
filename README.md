# End-to-End Machine Learning Project
## Predicting CO₂ Capture Capacity of Amine-Functionalised Solid Sorbents

**Course:** ChE442 — Machine Learning for Chemical Engineering  
**Project type:** Supervised regression  
**Dataset:** `Data set for ML proj/dataset.xlsx` (1,336 literature-curated experiments, 29 columns, 52 DOI sources)

**Formatted Stage 2 report:** [`report/Stage2_ML_Pipeline_Report.pdf`](report/Stage2_ML_Pipeline_Report.pdf) — an 18-page PDF built from the pipeline outputs in `outputs/`.

---

## 1. Stage 1 — Problem Framing

### 1.1 Chemical engineering system

Solid amine sorbents capture CO₂ by chemisorption: CO₂ reacts with amine sites
(primary, secondary and tertiary) grafted onto a porous support such as silica,
alumina or a polymer. The **CO₂ capacity (mmol/g)** is the key performance
indicator because it fixes the sorbent circulation rate, vessel size and
regeneration energy per tonne of CO₂ captured.

The capacity is controlled by a coupled set of material and process variables:

- amine type and loading (organic content, N content, 1°/2°/3° ratio),
- support texture (BET area, pore volume, pore diameter),
- process conditions (CO₂ concentration, temperature, humidity, flow rate,
  adsorption time).

### 1.2 Problem statement

Experimental campaigns to measure CO₂ capacity are slow and expensive, and the
literature is fragmented across dozens of studies with inconsistent sorbent
formulations. There is no simple mechanistic equation that maps formulation and
operating conditions to capacity across this diversity.

**ML task:** train a supervised **regression** model that predicts
`CO₂ Capacity (mmol/g)` from formulation and process descriptors, then optimise
the model and quantify the improvement over a baseline.

### 1.3 Why machine learning instead of mechanistic modelling

- The adsorption mechanism combines thermodynamics, kinetics and mass transfer;
  a first-principles model would need parameters (site densities, diffusivities,
  equilibrium constants) that are not reported consistently across 52 papers.
- The response is strongly **non-linear and interactive** (e.g. amine loading
  helps only while pores remain accessible).
- A data-driven model can learn these interactions directly from the compiled
  experiments and screen candidate sorbents before synthesis.
- The dataset (1,333 usable rows, 21 features) is large enough for a
  regularised linear baseline and a tree ensemble.

### 1.4 Dataset

| Item | Value |
|---|---|
| Raw rows × columns | 1,336 × 29 |
| Duplicate rows removed | 2 |
| Rows with missing target removed | 1 |
| Rows used | **1,333** |
| Train / test split | **1,066 / 267** (80/20, `random_state=42`) |
| Features after engineering | **21** (17 numeric, 4 categorical) |
| Sources (DOIs) | 52 |

---

## 2. Stage 2 — Preprocessing Strategy and Justification

### 2.1 Cleaning

| Step | Action | Justification |
|---|---|---|
| Missing-value convention | `"-"` → `NaN` | The compiled dataset uses `"-"` for "not reported". Treating it as text would corrupt numeric columns. |
| Type repair | All non-categorical columns coerced with `pd.to_numeric(errors="coerce")` | Some numeric columns were stored as text after CSV export; coercion restores the correct dtype. |
| Duplicates | 2 exact duplicate rows removed | Duplicates would let the same experiment appear in train and test, inflating apparent accuracy. |
| Missing target | 1 row removed | A regression model cannot learn from an unlabelled target. |

### 2.2 Columns removed before modelling (leakage audit)

| Removed column | Reason |
|---|---|
| `DOI` | Literature identifier — memorisation, not a physical input. |
| `Amine Efficiency (mmol/mmol)` | Algebraically derived from capacity and N content (r = 0.789 with target) — **direct target leakage**. |
| `Time to Half Saturation`, `Time to 90% Saturation` | Post-adsorption kinetic outcomes, measured after capacity — leakage. |
| `Heat of Adsorption` | 96.9 % missing and a measured outcome. |
| `Weight Loss Stability`, `Capacity Loss Stability` | 96.0 % / 83.8 % missing and post-cycling outcomes. |
| `Desorption Temperature`, `Cycle Number` | 83.8 % missing and regeneration/cycling conditions, not adsorption inputs. |

No further columns exceeded the 50 % missing threshold after this audit.

### 2.3 Feature engineering

- `1°, 2°, 3° Amine Ratio` is stored as a string such as `"1.81:1.52:1"`.
  It is converted to three normalised fractions
  (`Amine_Fraction_1/2/3`, summing to 1) so the model can use amine speciation
  as numeric chemistry descriptors.
- In `Amine 2 or Additve 2` and `Addtive 3`, the value `0` means "no second
  amine / no additive". It is mapped to the explicit category `"None"` so the
  encoder does not treat it as a missing value.

### 2.4 Missing-value imputation

- **Numeric:** median imputation. The descriptors are skewed and contain
  genuine extremes; the median is robust to both.
- **Categorical:** most-frequent imputation.
- All imputers are fitted **inside the scikit-learn pipeline on `X_train` only**,
  then applied to `X_test` — no test information leaks into preprocessing.

### 2.5 Scaling

- `StandardScaler` (zero mean, unit variance) on numeric features.
- Required for the Ridge baseline because its L2 penalty is scale-dependent.
- Tree models are scale-invariant, but sharing one preprocessing pipeline keeps
  the comparison fair and the code reproducible.

### 2.6 Encoding

- `OneHotEncoder(drop="first", handle_unknown="ignore")`.
- `drop="first"` avoids the dummy-variable trap for the linear baseline.
- `handle_unknown="ignore"` lets the model score new sorbents containing an
  amine/support category that was absent from the training fold.

### 2.7 Outliers

Outliers were **audited but not deleted**. The IQR counts reflect genuine
material and process diversity (very high-surface-area supports, extreme amine
loadings), not sensor noise. Deleting them would bias the model against the
high-capacity sorbents the application is meant to discover. Tree ensembles are
also robust to feature-space outliers.

### 2.8 Data splitting and leakage control

1. Clean rows and engineer features.
2. **Split 80/20 before any fitting.**
3. Fit imputation, scaling and encoding on `X_train` only (pipeline).
4. Tune hyperparameters with cross-validation **inside the training set**.
5. Touch the test set once, for the final comparison.

No SMOTE or resampling is used because the task is regression, not
classification.

---

## 3. Model Development and Optimisation

### 3.1 Baseline — Ridge Regression

**Why:** a linear model is the correct first benchmark: it is interpretable,
fast, and shows how much of the capacity is explained by additive linear
effects. After one-hot encoding there are ~98 correlated features, so ordinary
least squares is unstable; **Ridge (L2, `alpha=1.0`)** controls the
multicollinearity while keeping the model linear.

### 3.2 Optimised model — Random Forest Regressor

**Why:** capacity is non-linear and interactive (amine loading × pore
accessibility × temperature). A random forest captures these effects, needs no
distributional assumptions, handles mixed numeric/categorical data and is
robust to the remaining outliers.

**Tuning:** `RandomizedSearchCV`, 3-fold CV on the training set, scoring =
negative RMSE. The search reports each completed fit and uses all but one
available CPU core by default; set `CO2_PIPELINE_N_JOBS=1` to run serially or
choose another worker count (`-1` uses all available cores).

| Hyperparameter | Search space | Selected |
|---|---|---|
| `n_estimators` | 300, 500, 700 | **500** |
| `max_depth` | None, 20, 30, 40 | **30** |
| `min_samples_split` | 2, 5, 10 | **2** |
| `min_samples_leaf` | 1, 2, 4 | **1** |
| `max_features` | 0.3, 0.5, 0.7, 1.0 | **0.7** |

Best CV RMSE: **0.4706 mmol/g**.

---

## 4. Results and Quantitative Comparison

### 4.1 Test-set metrics

| Model | Split | R² | RMSE (mmol/g) | MAE (mmol/g) |
|---|---|---|---|---|
| Ridge Regression (baseline) | Train | 0.8184 | 0.6083 | 0.4658 |
| Ridge Regression (baseline) | Test | 0.7884 | 0.6303 | 0.4912 |
| Random Forest (default) | Test | 0.8937 | 0.4467 | 0.2877 |
| **Random Forest (optimised)** | Train | 0.9862 | 0.1679 | 0.1080 |
| **Random Forest (optimised)** | Test | **0.8961** | **0.4417** | **0.2863** |

### 4.2 Baseline vs optimised

| Metric | Ridge baseline | Optimised RF | Change |
|---|---|---|---|
| Test R² | 0.7884 | 0.8961 | **+0.1077** |
| Test RMSE | 0.6303 | 0.4417 | **−0.1886 mmol/g (−29.9 %)** |
| Test MAE | 0.4912 | 0.2863 | **−0.2049 mmol/g (−41.7 %)** |
| 5-fold CV RMSE | 0.6784 | 0.4706 | **−0.2078 mmol/g** |

The tuned forest is selected by cross-validation; the default forest scores
0.8937 on this particular 267-row test split, essentially the same as the tuned
model. The tuned model is preferred because its cross-validated error is lower
and the test set is never used for selection.

### 4.3 What the metrics mean physically

- **R² = 0.896** → the model explains 89.6 % of the variance in capacity across
  chemically diverse sorbents. The remaining 10.4 % is attributable to
  unmeasured variables (support pretreatment, amine grafting density,
  measurement protocol) and batch effects between the 52 studies.
- **RMSE = 0.442 mmol/g** → typical prediction error. Relative to the mean
  capacity of 1.899 mmol/g this is **23.3 %**, i.e. a screening-grade model,
  not a replacement for bench measurement.
- **MAE = 0.286 mmol/g** → the median-sized error is smaller than the RMSE,
  showing that most predictions are good and a minority of high-capacity
  outliers dominate the squared error.
- **Ridge R² = 0.788** → roughly four-fifths of the capacity trend is captured
  by additive linear effects; the +0.108 R² gain of the forest quantifies the
  non-linear/interaction contribution.

---

## 5. Engineering Interpretation

### 5.1 Feature importance (aggregated Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Organic Content on Adsorbent Basis (%) | 29.0 % |
| 2 | N Content on Adsorbent Basis (mmol/g) | 14.1 % |
| 3 | Pore Volume of Solid Support (cm³/g) | 9.2 % |
| 4 | CO₂ Concentration (vol%) | 9.1 % |
| 5 | Average Pore Diameter (nm) | 8.4 % |
| 6 | Adsorption Temperature (°C) | 7.0 % |
| 7 | MW or Mn (g/mol) | 4.4 % |
| 8 | Amine 1 or Additive 1 | 4.3 % |
| 9 | Amine_Fraction_1 (primary amine) | 3.1 % |
| 10 | BET Surface Area of Solid Support (m²/g) | 2.9 % |

### 5.2 Physical meaning

1. **Organic content and N content dominate (≈43 % combined).** They are direct
   measures of amine loading and reactive nitrogen site density. More amine
   sites mean more CO₂ can be bound as carbamate/bicarbonate — until steric
   crowding or pore blocking limits accessibility.
2. **Pore volume and pore diameter are the next controls (≈18 %).** They govern
   Knudsen/molecular diffusion of CO₂ into the support and the accessibility of
   grafted amines. Large pores improve utilisation of the amine loading.
3. **CO₂ concentration raises capacity** by increasing the partial-pressure
   driving force for adsorption.
4. **Temperature shows a weak *positive* marginal trend in this dataset**
   (≈ +0.2 mmol/g from 30 to 100 °C). This is opposite to the exothermic
   equilibrium expectation. The likely explanation is confounding: experiments
   run at higher temperature used different, often higher-capacity sorbents.
   The model therefore captures a correlation, not a causal temperature
   response; controlled isothermal tests are needed to isolate it.
5. **Amine type matters.** Primary amines (higher `Amine_Fraction_1`) tend to
   form stable carbamates; the secondary/tertiary fraction and the specific
   amine identity modulate capacity and regeneration behaviour.
6. **The Ridge → forest gap** shows that capacity is not a simple additive
   function of the descriptors; formulation–texture interactions matter.

### 5.3 Limitations

- Data are compiled from 52 independent studies; unmeasured batch effects and
  inconsistent measurement protocols remain.
- Predictions are valid for **interpolation inside the training ranges**, not
  for extrapolation to new chemistries.
- Feature importance is predictive, not causal.
- The test set has only 267 rows, so differences smaller than ~0.01 R² should
  not be over-interpreted.

---

## 6. Project Files

```
End_to_End_ML_Project/
├── app.py                           # Streamlit GUI — hosted build
├── app_local.py                     # Streamlit GUI — local build with retraining
├── viz3d.py                         # 3D figures, PCA map and screening simulations
├── co2_capture_ml_pipeline.py       # complete runnable pipeline (backend)
├── dataset.csv                      # dataset used by the pipeline
├── requirements.txt                 # pinned Python dependencies
├── requirements-modern.txt          # Python 3.13+ fallback dependencies
├── VERSION                          # release version
├── README.md                        # this report
├── docs/
│   ├── INSTALL.md                   # end-user install guide
│   ├── SIMULATION.md                # studio equations, assumptions, checks
│   └── DESIGN.md                    # palette, type and motion reference
├── setup/                           # install and uninstall entry points
│   ├── install.bat / install.ps1    # Windows installer
│   ├── install.command / install.sh # macOS / Linux installer
│   └── uninstall.bat / uninstall.sh # uninstallers
├── runners/                         # pipeline and GUI runners
│   ├── run.bat / run.ps1 / run.sh   # retrain the model
│   └── run_app.ps1 / run_app.sh     # launch the interface
├── scripts/
│   ├── install.py                   # cross-platform installer core
│   ├── launcher.py                  # starts the app on a free port + browser
│   ├── verify_studio.py             # reproducible simulation checks
│   └── build_release.py             # builds the distributable ZIP
├── launchers/                       # generated double-click launchers
├── data/
│   ├── backups/                     # previous datasets, timestamped
│   └── uploads/                     # copies of uploaded datasets
├── static/fonts/                    # bundled WOFF2 fonts for offline use
├── .streamlit/config.toml           # GUI theme + static serving
└── outputs/
    ├── logs/training_log.txt        # full console output of the last run
    ├── model_comparison.csv         # train/test metrics for all models
    ├── feature_importance.csv       # aggregated RF importance
    ├── best_model.joblib            # fitted pipeline (preprocessing + model)
    ├── model_metadata.json          # features, params, metrics
    ├── engineering_summary.txt      # auto-generated interpretation
    └── plots/
        ├── 01_target_distribution.png
        ├── 02_missing_values.png
        ├── 03_correlation_heatmap.png
        ├── 04_parity_plot.png
        ├── 05_residuals.png
        ├── 06_model_comparison.png
        ├── 07_feature_importance.png
        ├── 08_sensitivity_partial_dependence.png
        └── 09_learning_curve.png
```

## 7. How to Run

### Easiest way (one file)

Double-click the **START_HERE** file for your system. It automatically installs missing dependencies, opens VS Code (if installed), runs the training pipeline (so you see training results in the terminal), then launches the GUI.

| Platform | Double-click this |
| --- | --- |
| Windows | `START_HERE.bat` |
| macOS | `START_HERE.command` |
| Linux | `START_HERE.sh` (or run `./START_HERE.sh`) |

The first run may take a few minutes while it downloads/installs Python packages and runs training.

### Manual launcher (also works)

| Platform | One-time install | Start the app |
| --- | --- | --- |
| Windows | `setup\install.bat` | `launchers/Start CO2 Predictor.bat` |
| macOS | `setup/install.command` | `launchers/Start CO2 Predictor.command` |
| Linux | `./setup/install.sh` | `./launchers/start-co2-predictor.sh` |

The installer creates a project-local `.venv`, installs the pinned dependencies (including Plotly), verifies model artefacts, and writes the launchers.

**If something looks broken:** run the doctor check, then start with the launcher:

```bash
./setup/install.sh --check
./launchers/start-co2-predictor.sh
```

The launcher also auto-installs missing packages and cleans up stale project Streamlit processes.

See `docs/INSTALL.md` for offline installs, troubleshooting, retraining and uninstalling.

### Advanced (manual)

```bash
cd "End_to_End_ML_Project"
./runners/run.sh          # retrain pipeline
./runners/run_app.sh      # start app (uses project .venv)
```

### Manual run

```bash
cd "End_to_End_ML_Project"
MPLBACKEND=Agg ../.venv/bin/python co2_capture_ml_pipeline.py
```

### Run from PowerShell / Windows

```powershell
cd "C:\path\to\End_to_End_ML_Project"
.\runners\run.ps1          # runs co2_capture_ml_pipeline.py directly
```

Double-click **`runners/run.bat`** for the same pipeline run without a terminal. The
script prefers the project `.venv`, then a parent `.venv`, then `py -3` or
`python`, and sets `MPLBACKEND=Agg` so plots are written without a display. It
does not call `runners/run.sh`.

Alternatively, open **Run and Debug** in VS Code and select **Run CO2 capture
pipeline**.

The script prints every preprocessing decision, the leakage audit, model
metrics, cross-validation results and the engineering interpretation. All
figures and artefacts are written to `outputs/`. Both `runners/run.sh` and `runners/run.ps1`
also save the complete console output to `outputs/logs/training_log.txt`, which
the local build's Backend tab reads automatically. In-app retraining writes the
same file.

Requirements are pinned in `requirements.txt`: `pandas`, `numpy`,
`scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`, `openpyxl`,
`xlrd`, `streamlit`. If `dataset.csv` is absent the script automatically falls back to
`../Data set for ML proj/dataset.xlsx` (requires `openpyxl`).

### Launch the GUI

The interface has two entry points that share the same code:

| File | Purpose | Training controls |
| --- | --- | --- |
| `app.py` | Deployment build for hosting | No — loads saved artefacts only |
| `app_local.py` | Local VS Code build | Yes — adds a **Backend** tab |

Hosted-style build (what visitors see):

```bash
cd "End_to_End_ML_Project"
./runners/run_app.sh
```

Local build with the Backend tab:

```bash
cd "End_to_End_ML_Project"
./runners/run_app.sh local
```

Then open the local URL printed by Streamlit (normally
`http://localhost:8501`). On Windows:

```powershell
.\runners\run_app.ps1          # hosted-style build
.\runners\run_app.ps1 -Local   # local build with retraining
```

`app_local.py` imports the interface from `app.py`, so the two builds never
drift apart. The deployment build never exposes a retraining control.

### Offline use

The GUI runs without an internet connection. It reads the dataset, model
artefacts and interface fonts from the project folder; there are no external
script, font or API requests. Streamlit telemetry is disabled in
`.streamlit/config.toml` (`browser.gatherUsageStats = false`), and the fonts
are bundled as WOFF2 files under `static/fonts/`, served locally through
`server.enableStaticServing = true`.

The only step that needs internet is the one-time dependency install
(`./setup/install.sh`, `setup/install.bat`, `setup/install.command`, or
`pip install -r requirements.txt`). After that:

```bash
./runners/run_app.sh          # works with Wi-Fi switched off
```

For a machine that never has internet, run
`python -m pip download -r requirements.txt -d wheels` on a connected PC, copy
the project and the `wheels/` folder, then install with `--offline`
(`./setup/install.sh --offline` or `setup/install.bat --offline`). See `docs/INSTALL.md` §4.

The interface uses the operating system's SF Pro (macOS) or Segoe UI
(Windows) stack, with the bundled Epilogue WOFF2 files as a fallback. If those
files are missing the app still runs with the system sans-serif.

---

## 8. Stage 3 — Streamlit GUI

The front-end is split into two entry points that share one interface:

- **`app.py` — deployment build.** Loads the saved artefacts and never trains.
  This is the file Streamlit Community Cloud runs.
- **`app_local.py` — local VS Code build.** Imports `main` from `app.py` and
  calls it with `dev=True`, which adds a **Backend** tab for retraining and
  refreshing the model.

Both builds treat `co2_capture_ml_pipeline.py` as the backend; the pipeline
script is never modified by the app. The installer generates platform
launchers in `launchers/` (`Start CO2 Predictor.*`,
`start-co2-predictor*.sh`) that call `scripts/launcher.py`, which selects a
free port, waits for the health endpoint, opens the browser and shuts the
server down cleanly on Ctrl+C.

### Features

- **Guided walkthrough** — a four-step introduction for first-time users,
  followed by numbered sections: 01 sorbent identity, 02 loading and texture,
  03 process conditions, 04 result, 05 what-if. The guide can be hidden, and a
  reset control restores the typical literature values.
- **Unit-labelled inputs** — support material, amine type, amine speciation,
  organic/N content, BET area, pore volume, pore diameter, molecular weight,
  CO₂ concentration, temperature, humidity, flow rate and adsorption time.
- **Live prediction** — the tuned Random Forest updates automatically as inputs
  change. The result panel shows the capacity, the change against the training
  median, the ensemble spread, the 5th–95th percentile tree range, and where
  the design sits on the measured capacity distribution.
- **What-if sensitivity** — one input is varied across the central 90 % of the
  training data while the rest of the design is held fixed.
- **3D visuals (optional)** — four interactive views driven by the trained
  model and the real dataset: a 3D response surface, a 3D PCA design-space map
  with the nearest measured experiments, a packed-bed breakthrough simulator
  (1-D advection, Langmuir isotherm, LDF uptake, Ergun and Wen–Yu checks), and a
  PID-vs-open-loop regeneration controller. Every output is labelled a screening
  estimate; the packed-bed solver reports its own mass-balance closure.
- **Model insights** — global feature importance, parity and residual plots,
  and the Ridge-vs-optimised comparison.
- **Engineering interpretation** — why amine loading, pore accessibility and
  CO₂ concentration control capacity, plus a warning that the temperature
  trend is confounded in the literature data.
- **Data and method** — preprocessing, leakage audit, model card and metrics.
- **Backend tab (local build only)** — dataset audit and upload (CSV, XLSX,
  XLS), a timestamped backup before any replacement, a restore control for the
  bundled dataset, artefact status with modification times, a one-click retrain
  that runs the pipeline and reloads the new model, a reload-from-disk control,
  the complete console log (also saved to `outputs/logs/training_log.txt`), a
  gallery of every generated plot with a ZIP download, and the active Random
  Forest settings.

The interface follows a glossy, Apple-style **liquid glass** system: a
near-white `#F5F5F7` canvas lit by soft blue, violet and rose light fields,
translucent panels with 30 px backdrop blur, hairline white borders and layered
specular highlights. Headings use the platform SF Pro / Segoe UI stack at 700
weight with tight −0.045 em tracking; body copy uses the same stack at
400–550. The capacity result sits in a 32 px glass card with a luminous 20 px
marker on a recessed glass tape. Layouts stack cleanly below 1000 px.

The palette is two-mode. Light mode uses `#F5F5F7` canvas, `#FBFBFD` glass,
`#1D1D1F` ink, `#6E6E73` secondary text and `#0066CC` primary blue. Dark mode
uses `#0A0A0C` canvas, `#1C1C1E` glass, `#F5F5F7` ink, `#A1A1A6` secondary
text and `#2997FF` blue. Primary actions are blue gradient pills, tabs are a
segmented control, and every text pair meets WCAG AA at 4.5:1 or better.

Use **Switch to dark mode / Switch to light mode** under *Appearance* in the
sidebar. The control changes the CSS tokens, the matplotlib chart colours and
the Streamlit widgets together, and the choice persists for the session. Both
themes are included in the app, so no network access or OS setting is needed.

### 3D visuals (optional)

The **3D visuals** tab turns the fitted model and the measured dataset into an
interactive design environment. Plotly renders in the browser from assets bundled
with Streamlit, so the studio works offline; no chart or JavaScript is fetched
from a CDN.

| View | What it shows |
| --- | --- |
| **3D response surface** | Predicted capacity over two chosen features while the rest of the current design is held fixed. The grid covers the central 90 % of each training range, so it is an interpolation view, not extrapolation. |
| **3D design-space map** | Every complete measured design projected onto three principal components and coloured by measured capacity. The nearest measured experiments are listed with their statistical distance, so a prediction can be compared with real evidence. |
| **Packed bed** | A one-dimensional isothermal column: first-order upwind advection, a Langmuir isotherm anchored to the ML equilibrium capacity, linear-driving-force uptake, Ergun pressure drop and a Wen–Yu minimum-fluidisation check. Outputs include 5 % breakthrough, 95 % saturation, utilisation, pressure drop, CO₂ per cycle, dry-ice mass and cycle energy. |
| **Regeneration control** | A lumped thermal model comparing a PID heater with a constant-power open loop. It shows setpoint tracking, overshoot, heater energy, desorbed fraction and off-gas purity, and can inject a step increase in heat loss. |

The packed-bed step is mass-conserving: the uptake in each cell is capped by the
CO₂ actually present, and the app prints the closure error (typically below
0.2 %). The model is a screening tool, not a validation of a particular column.
The dry-ice electricity term (default 0.40 kWh kg⁻¹) and the heat of adsorption
(default 70 kJ mol⁻¹) are editable assumptions, clearly marked as such. Full
equations, assumptions and references are in [`docs/SIMULATION.md`](docs/SIMULATION.md).

Run the reproducible checks with:

```bash
.venv/bin/python scripts/verify_studio.py
```

The script checks finiteness, mass-balance closure, grid sensitivity, the
expected direction of the breakthrough and control results, and unit sanity. It
uses only the real model, metadata and dataset.

### Hosting

The app is ready for Streamlit Community Cloud. Push the project folder to a
GitHub repository, create a new Streamlit app with **`app.py` as the main file**,
and keep `requirements.txt`, `dataset.csv`, `static/fonts/` and the `outputs/`
artefacts in the repository. `app_local.py` can stay in the repository as
documentation, but it is not the deployment entry point.

To refresh the hosted model:

1. Run `./runners/run_app.sh local` and use the Backend tab (or run `./runners/run.sh`).
2. Check the new metrics and prediction in the local app.
3. Commit the refreshed `outputs/` folder and push. The hosted app rebuilds and
   loads the new artefacts automatically.

The live URL must be submitted by 16 December.
