"""Canonical locations for router code, frozen step results, and reports."""
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PAPER_DIR = CODE_DIR.parent
ROOT = PAPER_DIR.parent
# Preserve the folder spelling requested for this workspace.
RESULTS_DIR = PAPER_DIR / 'resuslts'
E00_DIR = RESULTS_DIR / 'E00'
E01_DIR = RESULTS_DIR / 'E01'
E02_DIR = RESULTS_DIR / 'E02'
E03_DIR = RESULTS_DIR / 'E03'
REFINEMENT_DIR = E02_DIR / 'refinement'
DECISION_DIR = E02_DIR / 'decision'
REPORT_DIR = PAPER_DIR / 'report'
