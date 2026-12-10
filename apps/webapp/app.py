"""Streamlit multipage entry for the AutoOntic run viewer.

Usage:
    streamlit run apps/webapp/app.py
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("Statistics.py")), run_name="__main__")
