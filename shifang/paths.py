"""Read-only project resources. User sessions live under the selected data root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATASETS = ROOT / "datasets"
ARM_XML = ROOT / "shifang/physics/arm.xml"
STATIC = ROOT / "static"
