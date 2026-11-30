import threading
from typing import Any

import instructor


class InstructorClientPool:
    def __init__(self) -> None:
        self._clients: dict[tuple[str, bool], Any] = {}
        self._lock = threading.Lock()

    def get(self, model: str, async_client: bool) -> Any:
        key = (model, async_client)
        with self._lock:
            if key not in self._clients:
                self._clients[key] = (
                    instructor.from_provider(f"litellm/{model}", async_client=True)
                    if async_client
                    else instructor.from_provider(f"litellm/{model}")
                )
            return self._clients[key]


instructor_clients = InstructorClientPool()
