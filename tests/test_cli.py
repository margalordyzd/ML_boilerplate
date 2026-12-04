import logging
import sys
from pathlib import Path

import pytest

from ml_project.cli import main


def test_entry_point_reports_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ML_PROJECT_ENVIRONMENT", "test")
    monkeypatch.setenv("ML_PROJECT_LOG_LEVEL", "INFO")
    monkeypatch.setattr(sys, "argv", ["ml-project"])

    with caplog.at_level(logging.INFO):
        main()

    assert "Project ready in test environment." in caplog.text
