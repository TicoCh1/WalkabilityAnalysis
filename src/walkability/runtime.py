"""Workspace paths shared by the single production pipeline."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('WALKABILITY_ROOT', Path(__file__).resolve().parents[2])).resolve()
BUILD = ROOT / '.cache' / 'pipeline-native'
