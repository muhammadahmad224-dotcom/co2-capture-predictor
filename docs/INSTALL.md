# Install and run — CO₂ Capture Capacity Predictor

This guide is for anyone who wants to run the app on their own computer. You do
not need VS Code, and you do not need an internet connection after the one-time
install.

The app is a Streamlit interface for the ChE442 CO₂-capture machine-learning
project. It predicts CO₂ capacity (mmol/g) for amine-functionalised solid
sorbents from 21 formulation and process features.

---

## 1. What you need

- A computer running **Windows 10/11**, **macOS 12+**, or a modern **Linux**
  distribution.
- **Python 3.9 or newer** (3.12 is the recommended version).
- About **600 MB** of free disk space for Python packages and the model.
- Internet **only for the first install**. The app itself runs offline.

If Python is not installed, download it from
<https://www.python.org/downloads/>. On Windows, tick **“Add Python to PATH”**
during installation.

---

## 2. Install in one step

Open the project folder and run the installer for your system.

### Windows

Open the `setup/` folder and double-click **`install.bat`**.

Or open PowerShell in the project folder and run:

```powershell
.\setup\install.bat
```

### macOS

Open the `setup/` folder and double-click **`install.command`**.

If macOS blocks it, right-click the file, choose **Open**, then confirm. You can
also run it from Terminal:

```bash
./setup/install.command
```

### Linux

```bash
chmod +x setup/install.sh
./setup/install.sh
```

The installer creates a project-local `.venv`, installs the pinned packages,
checks the dataset and model files, and writes double-click launchers. On
Windows and macOS it also adds a desktop shortcut.

To skip the desktop shortcut:

```bash
./setup/install.sh --no-shortcut          # macOS / Linux
.\setup\install.bat --no-shortcut         # Windows
```

To check an existing install without changing anything:

```bash
./setup/install.sh --check
```

---

## 3. Start the app

### Double-click launchers

The installer creates these files in the `launchers/` folder:

| Platform | Normal build | Developer build |
| --- | --- | --- |
| Windows | `launchers\Start CO2 Predictor.bat` | `launchers\Start CO2 Predictor (Developer).bat` |
| macOS | `launchers/Start CO2 Predictor.command` | `launchers/Start CO2 Predictor (Developer).command` |
| Linux | `launchers/start-co2-predictor.sh` | `launchers/start-co2-predictor-dev.sh` |

Double-click the normal launcher (or the desktop shortcut). A browser window
opens at `http://localhost:8501`. If port 8501 is busy, the launcher picks the
next free port automatically.

### Command line

```bash
.venv/bin/python scripts/launcher.py          # macOS / Linux
.venv\Scripts\python.exe scripts\launcher.py  # Windows
```

Useful options:

```bash
python scripts/launcher.py --dev              # Backend tab with retraining controls
python scripts/launcher.py --port 8600        # force a specific port
python scripts/launcher.py --no-browser       # print the URL only
```

Press **Ctrl+C** in the launcher window, or close the window, to stop the app.

---

## 4. Offline install

The normal install downloads packages from the internet once. To install on a
machine that never has internet:

1. On a computer **with** internet, open the project folder and run:

   ```bash
   python -m pip download -r requirements.txt -d wheels
   ```

   On Windows you can use the project virtual environment:

   ```powershell
   .venv\Scripts\python.exe -m pip download -r requirements.txt -d wheels
   ```

2. Copy the whole project folder, including the new `wheels/` folder, to the
   offline machine.

3. Run the installer with the offline flag:

   ```bash
   ./setup/install.sh --offline          # macOS / Linux
   .\setup\install.bat --offline         # Windows
   ```

The app then reads the dataset, model artefacts and fonts from the project
folder. It makes no external network requests.

> Python 3.13+ uses `requirements-modern.txt`. If you build the wheel cache on
> an older Python, create it on the same Python version you will install with.

---

## 5. First time in the app

The interface has a short numbered walkthrough:

1. **Choose a support and amine system** — the material family.
2. **Set the formulation** — organic loading, nitrogen content, surface area,
   pore volume and pore diameter.
3. **Set the process conditions** — CO₂ concentration, temperature, humidity,
   flow rate and adsorption time.
4. **Read the result** — predicted capacity, tree spread and a 90 % range.
5. **Save candidates** — add designs to a shortlist and download them as CSV.

The walkthrough can be hidden once you know the controls. Use **Reset inputs**
to return every slider to the dataset median.

The **Model Insights** tab shows feature importance, parity and residual plots,
and the baseline-versus-tuned comparison. The **Data & Method** tab explains the
leakage controls and preprocessing.

---

## 6. Retraining the model (optional)

Retraining is only exposed in the **developer build**. It is never available in
the hosted build.

1. Start the developer launcher, or run `python scripts/launcher.py --dev`.
2. Open the **Backend** tab.
3. Choose **Retrain model**. The pipeline runs and rewrites the files in
   `outputs/`.
4. Choose **Reload from disk** to load the new artefacts without restarting.

The Backend tab also shows the complete console output, every generated plot
(with a ZIP download), and the active model settings. If you retrain from a
terminal, `runners/run.sh` and `runners/run.ps1` write the same log to
`outputs/logs/training_log.txt`; the Backend tab reads it automatically.

### Replace the dataset

In the **Backend** tab, scroll to **Active dataset** and use **Browse for a
dataset**. CSV, XLSX and XLS files are accepted. The app:

1. reads the file and checks for the required columns;
2. previews the rows and reports missing values or duplicates;
3. backs up the current `dataset.csv` to `data/backups/` with a timestamp;
4. writes the new file to `dataset.csv` and reindexes it to the pipeline schema.

After replacing the data, choose **Retrain model** to refit. **Restore bundled
dataset** puts the original file back. The hosted build never exposes these
controls.

You can also retrain from a terminal:

```bash
./runners/run.sh                 # macOS / Linux
runners\run.bat                 # Windows (runs run.ps1 directly)
```

`runners/run.ps1` runs `co2_capture_ml_pipeline.py` with the project virtual
environment. It does not call `runners/run.sh`.

The pipeline takes a few minutes. It prints the leakage audit, model comparison
and test metrics, then saves the new model, metadata, feature importance and
plots.

---

## 7. Troubleshooting

### “Python was not found” or “Python 3.9+ required”

Install Python 3.9–3.12 from <https://www.python.org/downloads/>. On Windows,
tick **Add Python to PATH**. Then run the installer again.

### The installer cannot create a virtual environment (Linux)

Install the venv package for your distribution, for example:

```bash
sudo apt install python3-venv     # Debian / Ubuntu
sudo dnf install python3-virtualenv  # Fedora
```

### macOS says the file “cannot be opened”

Right-click the launcher or installer, choose **Open**, and confirm. macOS
quarantines downloaded scripts the first time.

### The browser does not open

The launcher prints the URL. Open it manually, for example
`http://localhost:8501`. Use `--port` if another program is using that port.

### “The saved model could not be loaded”

The `outputs/` folder is missing or was built with a different scikit-learn
version. Re-run the pipeline (`runners\run.bat` or `./runners/run.sh`) or replace `outputs/`
with a fresh copy from the release archive.

### Packages fail to install on Python 3.13+

The installer automatically falls back to `requirements-modern.txt`. If a
package still fails, install Python 3.12 and run the installer again.

### The app is slow to start

The first start imports scikit-learn and loads the model, which can take a few
seconds. Later starts are faster. The launcher waits up to 90 seconds by
default.

---

## 8. Updating

Replace the project files with a newer release, but keep your `outputs/` folder
if you have retrained. Then run the installer again; it reuses the existing
`.venv` and updates the launchers.

To rebuild the model after updating the pipeline:

```bash
./runners/run.sh          # macOS / Linux
runners\run.bat           # Windows
```

---

## 9. Uninstall

### Windows

Open the `setup/` folder and double-click **`uninstall.bat`**, or run it from a terminal.

### macOS / Linux

```bash
chmod +x setup/uninstall.sh
./setup/uninstall.sh
```

This removes the project `.venv`, the generated launchers and the desktop
shortcut. Your dataset, model artefacts and source files are kept.

To remove everything, delete the project folder after uninstalling.

---

## 10. File map

```
End_to_End_ML_Project/
├── app.py                                       # hosted build
├── app_local.py                                 # local build (Backend tab)
├── co2_capture_ml_pipeline.py                   # training pipeline
├── dataset.csv                                  # training data
├── setup/
│   ├── install.bat / install.ps1                # Windows installer
│   ├── install.command / install.sh             # macOS / Linux installer
│   └── uninstall.bat / uninstall.sh             # uninstallers
├── runners/
│   ├── run.bat / run.ps1 / run.sh               # pipeline runners
│   └── run_app.ps1 / run_app.sh                 # GUI runners
├── scripts/
│   ├── install.py                               # installer core
│   ├── launcher.py                              # starts the app and browser
│   └── build_release.py                         # release ZIP builder
├── launchers/                                   # generated double-click launchers
├── data/
│   ├── backups/                                 # timestamped dataset backups
│   └── uploads/                                 # copies of uploaded datasets
├── outputs/                                     # model artefacts, logs and plots
├── static/fonts/                                # bundled offline fonts
├── requirements.txt                             # pinned dependencies
├── requirements-modern.txt                      # Python 3.13+ fallback
├── README.md                                    # project report
├── docs/
│   ├── INSTALL.md                               # this guide
│   └── DESIGN.md                                # interface design reference
└── VERSION
```

---

## 11. Quick reference

| Task | Windows | macOS / Linux |
| --- | --- | --- |
| Install | `setup\install.bat` | `./setup/install.sh` |
| Start app | `launchers\Start CO2 Predictor.bat` | `./launchers/start-co2-predictor.sh` |
| Start developer build | `launchers\Start CO2 Predictor (Developer).bat` | `./launchers/start-co2-predictor-dev.sh` |
| Retrain model | `runners\run.bat` | `./runners/run.sh` |
| Check install | `setup\install.bat --check` | `./setup/install.sh --check` |
| Offline install | `setup\install.bat --offline` | `./setup/install.sh --offline` |
| Uninstall | `setup\uninstall.bat` | `./setup/uninstall.sh` |

The app is a screening tool. Predictions are not experimental measurements.
Confirm shortlisted candidates with synthesis and breakthrough testing.
