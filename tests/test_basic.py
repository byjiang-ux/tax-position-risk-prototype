
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data_generator import generate_dataset


def test_dataset_generation():
    df = generate_dataset(100)

    assert len(df) == 100
    assert "risk_label" in df.columns
