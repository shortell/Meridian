from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from meridian.config import IngestionConfig, load_settings
from tests.conftest import REPO_ROOT


def test_repo_config_loads():
    settings = load_settings(REPO_ROOT / "config" / "settings.yaml")
    assert settings.ingestion.assets == ["BTC", "ETH", "SOL", "BNB", "XRP"]
    assert settings.ingestion.timeframes == ["1m"]
    assert settings.ingestion.start == datetime(2020, 8, 11, tzinfo=UTC)
    assert settings.symbols[0] == "BTC/USDT"
    assert settings.exchange.url_overrides["public"].startswith("https://data-api.binance.vision")
    # Relative data_root resolves against the config file, not the working directory.
    assert settings.paths.data_root == (REPO_ROOT / "data").resolve()


def test_config_path_from_env(tmp_path, monkeypatch):
    cfg = tmp_path / "custom.yaml"
    cfg.write_text("ingestion:\n  assets: [btc]\n  start: 2021-03-04\npaths:\n  data_root: store\n")
    monkeypatch.setenv("MERIDIAN_CONFIG", str(cfg))
    settings = load_settings()
    assert settings.ingestion.assets == ["BTC"]
    assert settings.ingestion.start == datetime(2021, 3, 4, tzinfo=UTC)
    assert settings.paths.data_root == (tmp_path / "store").resolve()


@pytest.mark.parametrize("kwargs", [
    {"assets": []},
    {"assets": ["BTC", "btc"]},
    {"assets": ["BTC/USDT"]},
    {"assets": ["BTC"], "timeframes": ["1w"]},
    {"assets": ["BTC"], "close_grace_seconds": -1},
])
def test_invalid_ingestion_config(kwargs):
    with pytest.raises(ValidationError):
        IngestionConfig(**kwargs)


def test_unknown_keys_rejected(tmp_path):
    cfg = tmp_path / "s.yaml"
    cfg.write_text("ingestion:\n  assets: [BTC]\n  typo_key: 1\n")
    with pytest.raises(ValidationError):
        load_settings(cfg)


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.yaml")
