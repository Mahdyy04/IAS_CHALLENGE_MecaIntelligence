import pickletools
import zipfile
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_configured_helmet_class_exists_in_bundled_checkpoint():
    with (PROJECT_ROOT / "config" / "zones.yaml").open(encoding="utf-8") as file:
        ppe_config = yaml.safe_load(file)["ppe_model"]

    model_path = PROJECT_ROOT / ppe_config["weights"]
    if not model_path.is_file():
        pytest.skip("Optional PPE checkpoint is not distributed with the project")

    with zipfile.ZipFile(model_path) as archive:
        metadata = archive.read("best/data.pkl")
    embedded_strings = {
        value
        for opcode, value, _ in pickletools.genops(metadata)
        if isinstance(value, str)
    }

    assert set(ppe_config["helmet_classes"]) <= embedded_strings
