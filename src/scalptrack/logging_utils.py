"""Small structured logging helpers used by the local and Streamlit runtimes."""

from __future__ import annotations

import json
import logging
import time
import uuid


def request_id() -> str:
    return uuid.uuid4().hex


def configure_logging(level: int = logging.INFO) -> None:
    """Configure one JSON formatter without logging image bytes or user data."""
    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            payload = {"ts": time.time(), "level": record.levelname, "logger": record.name,
                       "message": record.getMessage()}
            for key in ("request_id", "model_id", "config_id", "stage", "failure_category"):
                if hasattr(record, key):
                    payload[key] = getattr(record, key)
            if record.exc_info:
                payload['traceback'] = self.formatException(record.exc_info)
            return json.dumps(payload, sort_keys=True)

    root = logging.getLogger("scalptrack")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.setLevel(level)


def event(logger: logging.Logger, message: str, **fields) -> None:
    logger.info(message, extra={k: v for k, v in fields.items() if k in {
        "request_id", "model_id", "config_id", "stage", "failure_category"
    }})
