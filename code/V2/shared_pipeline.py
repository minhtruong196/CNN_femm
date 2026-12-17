"""Make the original FEMM pipeline available to V2 scripts run directly."""

from pathlib import Path
import sys


V1_CODE = Path(__file__).resolve().parents[1] / 'V1'
if str(V1_CODE) not in sys.path:
    sys.path.append(str(V1_CODE))
