"""
core/apps.py — AppConfig for the core application.

Responsibilities at startup:
  1. Connect allauth social account signals.
  2. Pre-load the custom YOLO damage detection model so the first
     request doesn't pay the loading penalty.
"""

from django.apps import AppConfig
import logging

logger = logging.getLogger(__name__)


class CoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "core"

    def ready(self):
        # 1. Connect allauth signals
        from core.signals import connect_allauth_signals
        connect_allauth_signals()

        # 2. Pre-load the YOLO damage detector (non-blocking — logs if not yet trained)
        try:
            from core.services.detector_service import load_model_at_startup
            load_model_at_startup()
        except Exception as exc:
            # Never crash Django startup because of model loading
            logger.warning(
                "YOLO model could not be pre-loaded at startup: %s. "
                "It will be loaded on first request instead.",
                exc,
            )
