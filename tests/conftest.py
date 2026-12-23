import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def small_neat_config_path(tmp_path):
    source = (ROOT / "config" / "neat.ini").read_text(encoding="utf-8")
    assert "pop_size = 100" in source
    path = tmp_path / "neat.ini"
    path.write_text(
        source.replace("pop_size = 100", "pop_size = 4", 1),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def small_neat_config(small_neat_config_path):
    from ai.config_loader import load_neat_config

    return load_neat_config(small_neat_config_path)
