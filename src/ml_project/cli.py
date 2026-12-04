"""Command-line entry point for the project scaffold."""

import argparse
import logging

from ml_project.config import Settings, TrackingSettings
from ml_project.tracking import configure_mlflow

logger = logging.getLogger(__name__)


def main() -> None:
    """Validate settings, configure tracking and report readiness.

    No model is trained or served.
    """
    parser = argparse.ArgumentParser(
        description="Validate the ML project setup; no training pipeline is included."
    )
    parser.parse_args()
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not configure_mlflow(TrackingSettings()):
        logger.info("MLflow tracking disabled.")
    logger.info("Project ready in %s environment.", settings.environment)
