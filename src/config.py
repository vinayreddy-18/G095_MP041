from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / "params.yaml", "r") as file:
    PARAMS = yaml.safe_load(file)
