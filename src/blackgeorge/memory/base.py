from typing import Any

MemoryScope = str


class MemoryStore:
    def write(self, key: str, value: Any, scope: MemoryScope) -> None:
        raise NotImplementedError

    def read(self, key: str, scope: MemoryScope) -> Any | None:
        raise NotImplementedError

    def search(self, query: str, scope: MemoryScope) -> list[tuple[str, Any]]:
        raise NotImplementedError

    def reset(self, scope: MemoryScope) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None


class ExternalMemoryStore(MemoryStore):
    pass


class InMemoryMemoryStore(MemoryStore):
    def __init__(self) -> None:
        self._data: dict[MemoryScope, dict[str, Any]] = {}

    def write(self, key: str, value: Any, scope: MemoryScope) -> None:
        self._data.setdefault(scope, {})[key] = value

    def read(self, key: str, scope: MemoryScope) -> Any | None:
        return self._data.get(scope, {}).get(key)

    def search(self, query: str, scope: MemoryScope) -> list[tuple[str, Any]]:
        return [
            (k, v) for k, v in self._data.get(scope, {}).items() if query in k or query in str(v)
        ]

    def reset(self, scope: MemoryScope) -> None:
        self._data.pop(scope, None)
