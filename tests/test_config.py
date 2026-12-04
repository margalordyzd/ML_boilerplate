from pathlib import Path

import pytest
from pydantic import ValidationError

from ml_project.config import Settings


def test_environment_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "ML_PROJECT_ENVIRONMENT=development\nML_PROJECT_LOG_LEVEL=WARNING\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ML_PROJECT_ENVIRONMENT", "production")
    monkeypatch.delenv("ML_PROJECT_LOG_LEVEL", raising=False)

    settings = Settings()

    assert settings.environment == "production"
    assert settings.log_level == "WARNING"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ML_PROJECT_LOG_LEVEL", "NOT_A_LEVEL"),
        ("ML_PROJECT_ENVIRONMENT", "prodution"),
    ],
)
def test_invalid_settings_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()
