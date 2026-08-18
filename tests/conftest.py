import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vibrodiag.config import AppConfig            # noqa: E402
from vibrodiag.simulate import SimulationSpec, simulate_to_file  # noqa: E402


@pytest.fixture(scope="session")
def app_config() -> AppConfig:
    return AppConfig()


@pytest.fixture(scope="session")
def sim_factory(tmp_path_factory):
    """(isim, hatalar) -> (kaynak, devir profili) üreten önbellekli fabrika."""
    root = tmp_path_factory.mktemp("sim")
    cache = {}

    def _make(name, faults=(), duration=16.0, rpm=1200.0, rpm_end=None, seed=5):
        key = (name, duration, rpm, rpm_end, seed)
        if key not in cache:
            spec = SimulationSpec(
                duration=duration, rpm_start=rpm, rpm_end=rpm_end,
                faults=list(faults), seed=seed,
            )
            cache[key] = simulate_to_file(root / f"{name}.f32", spec)
        return cache[key]

    return _make
