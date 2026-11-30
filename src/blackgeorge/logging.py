import json
import logging
from datetime import UTC, datetime
from typing import Any


class StructuredLogger:
    def __init__(
        self, name: str, level: int = logging.INFO, *, _context: dict[str, Any] | None = None
    ) -> None:
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.context: dict[str, Any] = _context or {}
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.NOTSET)
            self.logger.addHandler(handler)

    def with_context(self, **kwargs: Any) -> "StructuredLogger":
        return StructuredLogger(
            self.logger.name, self.logger.level, _context={**self.context, **kwargs}
        )

    def _log(self, level_no: int, message: str, fields: dict[str, Any]) -> None:
        if not self.logger.isEnabledFor(level_no):
            return
        record = {
            **self.context,
            **fields,
            "timestamp": datetime.now(UTC).isoformat(),
            "level": logging.getLevelName(level_no),
            "message": message,
        }
        self.logger.log(level_no, json.dumps(record, default=str))

    def debug(self, message: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, message, kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        self._log(logging.INFO, message, kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, message, kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, message, kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, message, kwargs)


def get_logger(name: str, level: int = logging.INFO) -> StructuredLogger:
    return StructuredLogger(name, level)
