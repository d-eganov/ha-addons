from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_repository_yaml() -> None:
    data = yaml.safe_load((REPO / "repository.yaml").read_text(encoding="utf-8"))
    assert data["name"] == "Denis Home Assistant Add-ons"
    assert data["url"] == "https://github.com/d-eganov/ha-addons"
    assert data["maintainer"] == "Denis Eganov"


def test_config_yaml() -> None:
    data = yaml.safe_load((REPO / "person-filter" / "config.yaml").read_text(encoding="utf-8"))
    assert data["name"] == "Person Filter"
    assert data["slug"] == "person_filter"
    assert data["version"] == "1.0.0"
    assert data["arch"] == ["amd64", "aarch64"]
    assert data["init"] is False
    assert data["startup"] == "services"
    assert data["boot"] == "auto"
    assert data["ports"]["8000/tcp"] == 8000
    options = data["options"]
    schema = data["schema"]
    assert set(options) == set(schema)
    assert options["confidence"] == 0.35
    assert options["debug_save"] is True
    assert options["exclude_zones_json"] == "{}"
