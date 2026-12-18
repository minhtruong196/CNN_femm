"""Load the existing FEMM/GA pipeline from V2 and V1."""

from pathlib import Path
import sys


V2_CODE = Path(__file__).resolve().parents[1] / 'V2'
if str(V2_CODE) not in sys.path:
    sys.path.append(str(V2_CODE))

from shared_pipeline import V1_CODE
