"""
CO2 Capture Capacity Predictor — local VS Code build
=====================================================
Development entry point. It reuses the full interface in app.py and adds a
Backend tab for replacing the dataset, retraining the model, reloading refreshed
artefacts, reading the complete training log and browsing the generated plots.

Run from the project folder:
    streamlit run app_local.py
or:
    ./run_app.sh local
    ./launchers/start-co2-predictor-dev.sh
"""

from __future__ import annotations

from app import main

if __name__ == "__main__":
    main(dev=True)
