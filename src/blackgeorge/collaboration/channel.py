from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any, Literal

from blackgeorge.utils import new_id, utc_now


@dataclass(frozen=True)
class ChannelMessage:
    id: str
    sender: str
    recipient: str | None
    content: Any
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


BroadcastMode = Literal["all", "one_shot"]


class Channel:
    def __init__(self) -> None:
        self._messages: dict[str, list[ChannelMessage]] = {}
        self._broadcast: list[ChannelMessage] = []
        self._broadcast_positions: dict[str, int] = {}
        self._lock = Lock()

    def _post(
        self, sender: str, recipient: str | None, content: Any, metadata: dict[str, Any] | None
    ) -> ChannelMessage:
        msg = ChannelMessage(
            new_id(),
            sender,
            recipient,
            deepcopy(content),
            utc_now(),
            deepcopy(metadata) if metadata is not None else {},
        )
        with self._lock:
            if recipient is None:
                self._broadcast.append(msg)
            else:
                self._messages.setdefault(recipient, []).append(msg)
        return deepcopy(msg)

    def send(
        self, sender: str, recipient: str, content: Any, metadata: dict[str, Any] | None = None
    ) -> ChannelMessage:
        return self._post(sender, recipient, content, metadata)

    async def asend(
        self, sender: str, recipient: str, content: Any, metadata: dict[str, Any] | None = None
    ) -> ChannelMessage:
        return self.send(sender, recipient, content, metadata)

    def broadcast(
        self, sender: str, content: Any, metadata: dict[str, Any] | None = None
    ) -> ChannelMessage:
        return self._post(sender, None, content, metadata)

    async def abroadcast(
        self, sender: str, content: Any, metadata: dict[str, Any] | None = None
    ) -> ChannelMessage:
        return self.broadcast(sender, content, metadata)

    def receive(
        self, recipient: str, clear: bool = True, broadcast_mode: BroadcastMode = "one_shot"
    ) -> list[ChannelMessage]:
        if broadcast_mode not in ("one_shot", "all"):
            raise ValueError("broadcast_mode must be 'one_shot' or 'all'")
        with self._lock:
            direct = (
                self._messages.pop(recipient, [])
                if clear
                else list(self._messages.get(recipient, ()))
            )
            if broadcast_mode == "one_shot":
                broadcasts = self._broadcast[self._broadcast_positions.get(recipient, 0) :]
                if clear:
                    self._broadcast_positions[recipient] = len(self._broadcast)
            else:
                broadcasts = list(self._broadcast)
        return deepcopy(sorted([*direct, *broadcasts], key=lambda m: m.timestamp))

    async def areceive(
        self, recipient: str, clear: bool = True, broadcast_mode: BroadcastMode = "one_shot"
    ) -> list[ChannelMessage]:
        return self.receive(recipient, clear, broadcast_mode)

    def peek(self, recipient: str) -> list[ChannelMessage]:
        return self.receive(recipient, clear=False)

    async def apeek(self, recipient: str) -> list[ChannelMessage]:
        return self.receive(recipient, clear=False)

    def clear(self, recipient: str | None = None) -> None:
        with self._lock:
            if recipient is None:
                self._messages.clear()
                self._broadcast.clear()
                self._broadcast_positions.clear()
            else:
                self._messages.pop(recipient, None)
                self._broadcast_positions[recipient] = len(self._broadcast)

    async def aclear(self, recipient: str | None = None) -> None:
        self.clear(recipient)

    def all_messages(self) -> list[ChannelMessage]:
        with self._lock:
            msgs = [m for bucket in self._messages.values() for m in bucket] + self._broadcast
        return deepcopy(sorted(msgs, key=lambda m: m.timestamp))

    async def aall_messages(self) -> list[ChannelMessage]:
        return self.all_messages()
