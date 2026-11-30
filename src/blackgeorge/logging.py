import json
import logging
from datetime import UTC, datetime
from typing import Any


class StructuredLogger:
    def __init__(self, name: str, level: int = logging.INFO) -> None:
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.context: dict[str, Any] = {}

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.NOTSET)
            self.logger.addHandler(handler)

    def with_context(self, **kwargs: Any) -> "StructuredLogger":
        new_logger = StructuredLogger(self.logger.name, self.logger.level)
        new_logger.context = {**self.context, **kwargs}
        new_logger.logger = self.logger
        return new_logger

    def _format(self, level: str, message: str, fields: dict[str, Any]) -> str:
        record = {
            **self.context,
            **fields,
            "timestamp": datetime.now(UTC).isoformat(),
            "level": level,
            "message": message,
        }
        return json.dumps(record, default=str)

    def _log(self, level_no: int, level_name: str, message: str, fields: dict[str, Any]) -> None:
        if self.logger.isEnabledFor(level_no):
            self.logger.log(level_no, self._format(level_name, message, fields))

    def debug(self, message: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, "DEBUG", message, kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        self._log(logging.INFO, "INFO", message, kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, "WARNING", message, kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, "ERROR", message, kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, "CRITICAL", message, kwargs)


def get_logger(name: str, level: int = logging.INFO) -> StructuredLogger:
    return StructuredLogger(name, level)
