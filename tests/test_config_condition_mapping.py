from pathlib import Path

import pytest

from ariadne.utils.config import Config


def test_config_uses_config_condition_mapping_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ariadne.utils.config.get_project_root", lambda: tmp_path)

    (tmp_path / "config_condition_mapping.yaml").write_text(
        "hecate_search:\n  filter:\n    standard_concept:\n      - S\n",
        encoding="utf-8",
    )

    config = Config()

    assert config is not None


def test_config_does_not_fallback_to_config_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ariadne.utils.config.get_project_root", lambda: tmp_path)

    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        Config()


def test_repo_config_classification_paths_resolve_to_project_files():
    classification = Config().hierarchy.classification

    assert Path(classification.toolkit_jar).is_file()
    assert Path(classification.base_release_zip).is_absolute()
    assert Path(classification.base_release_zip).name.endswith(".zip")


