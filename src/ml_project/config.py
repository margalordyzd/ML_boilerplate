"""Validated application configuration."""

import re
from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_FLAVOR_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class Settings(BaseSettings):
    """Load project settings from the environment or a local dotenv file."""

    model_config = SettingsConfigDict(
        env_prefix="ML_PROJECT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class TrackingSettings(BaseSettings):
    """Configure optional MLflow experiment tracking, tracing and model registry.

    Tracking is disabled by default so the project runs without MLflow installed.
    Unset URIs defer to MLflow's own defaults and ``MLFLOW_*`` variables.
    """

    model_config = SettingsConfigDict(
        env_prefix="ML_PROJECT_MLFLOW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = False
    tracking_uri: str | None = None
    registry_uri: str | None = None
    experiment_name: str = "ml-project"
    autolog: Annotated[tuple[str, ...], NoDecode] = ()

    @field_validator("experiment_name")
    @classmethod
    def _require_experiment_name(cls, value: str) -> str:
        """Reject blank experiment names.

        Args:
            value: Configured experiment name.

        Returns:
            The stripped experiment name.

        Raises:
            ValueError: If the name is blank.
        """
        stripped = value.strip()
        if not stripped:
            raise ValueError("experiment_name must not be blank")
        return stripped

    @field_validator("autolog", mode="before")
    @classmethod
    def _parse_autolog(cls, value: object) -> object:
        """Parse comma-separated autolog targets and validate their names.

        Args:
            value: A comma-separated string or a sequence of names.

        Returns:
            A tuple of lower-case MLflow flavor names, or ``("all",)``.

        Raises:
            ValueError: If a name is not a valid MLflow flavor module name or
                ``all`` is combined with specific flavors.
        """
        items = value.split(",") if isinstance(value, str) else value
        if not isinstance(items, list | tuple):
            return value
        names = tuple(str(item).strip().lower() for item in items if str(item).strip())
        invalid = [name for name in names if not _FLAVOR_PATTERN.fullmatch(name)]
        if invalid:
            raise ValueError(f"invalid autolog flavor names: {invalid}")
        if "all" in names and len(names) > 1:
            raise ValueError("'all' cannot be combined with specific flavors")
        return names
