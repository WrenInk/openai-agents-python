"""Live user input shared between processes."""

from __future__ import annotations

import asyncio
import hashlib
import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .exceptions import (
    UserError,
    _detach_data_redacted_error_traceback,
    _mark_error_data_redacted,
    _prepare_data_redacted_error,
    _raise_data_redacted_error,
)
from .memory.session import await_session_mutation

if TYPE_CHECKING:
    from .run_internal.live_input import DistributedConsumer

_T = TypeVar("_T")
_Kind = Literal["input", "steer"]
_P = ParamSpec("_P")


def _safe_errors(
    method: Callable[_P, Coroutine[Any, Any, _T]],
) -> Callable[_P, Coroutine[Any, Any, _T]]:
    """Keep records, producer arguments and adapter instances out of queue failure frames."""

    @wraps(method)
    async def call(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return await method(*args, **kwargs)
        except asyncio.CancelledError as cancellation:
            failure = _prepare_data_redacted_error(cancellation)
        except UserError as error:
            _mark_error_data_redacted(error)
            _detach_data_redacted_error_traceback(error)
            failure = error
        del args, kwargs
        _raise_data_redacted_error(failure)

    return call


@_safe_errors
async def _await_queue_mutation(operation: Coroutine[Any, Any, _T]) -> _T:
    # The waiter can be cancelled independently of the protected storage operation.
    return await await_session_mutation(operation)


async def _storage_call(operation: Coroutine[Any, Any, _T]) -> _T:
    # A cancelled adapter future is a storage failure. Cancellation of the caller
    # still propagates through gather and waits for the adapter to unwind.
    result: _T | BaseException = (await asyncio.gather(operation, return_exceptions=True))[0]
    if isinstance(result, asyncio.CancelledError):
        raise ConnectionError("Queue storage operation was cancelled.")
    if isinstance(result, BaseException):
        raise result
    return result


def _size(text: str) -> int:
    try:
        return len(text.encode())
    except UnicodeEncodeError:
        pass
    raise UserError("Live input and message IDs must be valid UTF-8.")


@dataclass(frozen=True)
class RunInputMessage:
    """One occurrence of live text in enqueue order."""

    id: str
    sequence: int
    kind: _Kind
    text: str


@dataclass(frozen=True)
class RunInputRecovery:
    """Outstanding work for an authorized operator to reconcile after stopping the owner."""

    generation: int
    revision: str
    active: bool
    pending: tuple[RunInputMessage, ...]
    applying: tuple[RunInputMessage, ...]
    interrupted: tuple[RunInputMessage, ...] = ()


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Entry(_Record):
    id: str
    sequence: int = Field(gt=0)
    kind: _Kind
    text: str
    target: str | None
    applying: bool

    def message(self) -> RunInputMessage:
        return RunInputMessage(self.id, self.sequence, self.kind, self.text)


def _digest(kind: _Kind, text: str) -> str:
    return hashlib.sha256(kind.encode() + b":" + text.encode()).hexdigest()


def _valid_id(value: str) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 128 and _size(value) <= 128


class _State(_Record):
    version: int = Field(ge=1, le=1)
    revision: str
    generation: int = Field(ge=0)
    sequence: int = Field(ge=0)
    last_drain: str | None
    owner: str | None
    request: str | None
    entries: list[_Entry] = Field(max_length=64)
    receipts: dict[str, str] = Field(max_length=256)

    def validate_record(self) -> None:
        prior = 0
        seen = set(self.receipts)
        if not self.revision or (self.request is not None and not self.owner):
            raise ValueError
        if self.owner is not None and (not self.owner or not self.generation):
            raise ValueError
        if any(not _valid_id(k) or len(v) != 64 for k, v in self.receipts.items()):
            raise ValueError
        for item in self.entries:
            if (
                not _valid_id(item.id)
                or item.id in seen
                or not prior < item.sequence <= self.sequence
                or (item.target is not None and item.kind != "steer")
            ):
                raise ValueError
            seen.add(item.id)
            prior = item.sequence
        if sum(len(item.text.encode()) for item in self.entries) > 65536:
            raise ValueError

    def settle(self, ids: set[str]) -> None:
        for entry in self.entries:
            if entry.id in ids:
                self.receipts[entry.id] = _digest(entry.kind, entry.text)
        self.entries = [entry for entry in self.entries if entry.id not in ids]
        while len(self.receipts) > 256:
            del self.receipts[next(iter(self.receipts))]

    def matches_exclusive_write(self, current: _State) -> bool:
        # During an owned run or an exclusive prefix transfer, producers can
        # advance the revision without changing the result of this write.
        appended = current.entries[len(self.entries) :]
        return (
            current.generation == self.generation
            and current.owner == self.owner
            and current.request == self.request
            and current.last_drain == self.last_drain
            and current.receipts == self.receipts
            and current.entries[: len(self.entries)] == self.entries
            and current.sequence == self.sequence + len(appended)
            and all(
                entry.sequence == self.sequence + offset and not entry.applying
                for offset, entry in enumerate(appended, 1)
            )
        )

    def check_owner(self, owner: str) -> None:
        if self.owner != owner:
            raise UserError("Distributed input queue ownership changed.")


class DistributedRunInputQueue(ABC):
    """Bind one authorized run key to consistent, non-expiring storage.

    Implement the two binary storage operations. Isolate tenants and keep the record
    until producers and recovery attempts have finished. Configure storage timeouts.
    Runner.run acquires automatically. Wrap run_streamed and event consumption in
    an async queue.consumer() context to acquire before synchronous resume preparation.
    """

    def __init__(self, *, poll_interval: float = 0.25) -> None:
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be positive and finite.")
        self._poll_interval = poll_interval
        self._consumer: DistributedConsumer | None = None
        self._busy = False
        self._interrupted: tuple[RunInputMessage, ...] = ()

    @property
    def interrupted_transfer(self) -> tuple[RunInputMessage, ...]:
        """Local candidates from a failed handoff. Reconcile before using a new instance."""
        return self._interrupted

    @_safe_errors
    async def _claim(self) -> None:
        if self._interrupted:
            raise UserError("Reconcile interrupted_transfer before using a new queue instance.")
        if self._busy:
            raise UserError("An active run owns the distributed input queue.")
        self._busy = True

    @abstractmethod
    async def load(self) -> bytes | None:
        """Read the latest committed opaque record. Return None only for an absent key."""

    @abstractmethod
    async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
        """Replace an exact match atomically. None expects absence. Raise on uncertain writes."""

    @_safe_errors
    async def _read(self) -> tuple[bytes | None, _State]:
        try:
            data = await _storage_call(self.load())
            if data is None:
                return None, _State(
                    version=1,
                    revision="absent",
                    generation=0,
                    sequence=0,
                    last_drain=None,
                    owner=None,
                    request=None,
                    entries=[],
                    receipts={},
                )
            if not isinstance(data, bytes) or len(data) > 1024 * 1024:
                raise ValueError
            state = _State.model_validate_json(data)
            state.validate_record()
            return data, state
        except Exception:
            # Storage and validation errors can include the entire queue or credentials.
            pass
        raise UserError("Cannot read the distributed input queue. Check storage and record format.")

    @_safe_errors
    async def _update(
        self,
        change: Callable[[_State], _T],
        *,
        owner: str | None = None,
        committed: Callable[[_State, _State], bool] | None = None,
        on_conflict: Callable[[], None] | None = None,
    ) -> _T:
        for _ in range(32):
            data, state = await self._read()
            if owner is not None:
                state.check_owner(owner)
            result = change(state)
            state.revision = uuid4().hex
            replacement = state.model_dump_json().encode()
            try:
                applied = await _storage_call(self.compare_and_swap(data, replacement))
            except Exception:
                # A lost reply is not evidence of a failed commit.
                applied = None
            if applied is True:
                return result
            if applied is not False:
                _, current = await self._read()
                if (
                    current.revision == state.revision
                    or (owner is not None and state.matches_exclusive_write(current))
                    or (committed is not None and committed(state, current))
                ):
                    return result
                raise UserError("Queue write outcome unknown. Inspect recovery before retrying.")
            if on_conflict is not None:
                on_conflict()
            await asyncio.sleep(0)
        raise UserError("Too much contention on the distributed input queue.")

    @_safe_errors
    async def add_input(self, text: str, *, message_id: str | None = None) -> str:
        """Queue a follow-up. Reuse an ID for retries within the last 256 settled messages."""
        return await self._enqueue(text, message_id, "input")

    @_safe_errors
    async def steer(self, text: str, *, message_id: str | None = None) -> str:
        """Queue a correction and request a best-effort interruption of the current request."""
        return await self._enqueue(text, message_id, "steer")

    async def _enqueue(self, text: str, message_id: str | None, kind: _Kind) -> str:
        if not isinstance(text, str):
            raise TypeError("Live input must be a string")
        key = uuid4().hex if message_id is None else message_id
        if not _valid_id(key):
            raise UserError("message_id must contain 1 to 128 UTF-8 bytes.")
        if len(text) > 65536:
            raise UserError("Live input is limited to 64 KiB of UTF-8 text.")
        size = _size(text)
        if size > 65536:
            raise UserError("Live input is limited to 64 KiB of UTF-8 text.")
        target: str | None = None
        first = True

        def append(state: _State) -> str:
            nonlocal target, first
            if first:
                # Never retarget a delayed correction when a concurrent write wins.
                target = state.request if kind == "steer" else None
                first = False
            prior = state.receipts.get(key)
            for entry in state.entries:
                if entry.id == key:
                    prior = _digest(entry.kind, entry.text)
                    break
            if prior is not None:
                if prior != _digest(kind, text):
                    raise UserError("message_id was already used for different input.")
                return key
            if (
                len(state.entries) >= 64
                or size + sum(len(e.text.encode()) for e in state.entries) > 65536
            ):
                raise UserError(
                    "Live input is limited to 64 pending messages and 64 KiB of UTF-8 text."
                )
            state.sequence += 1
            state.entries.append(
                _Entry(
                    id=key,
                    sequence=state.sequence,
                    kind=kind,
                    text=text,
                    target=target,
                    applying=False,
                )
            )
            return key

        def committed(_: _State, state: _State) -> bool:
            return any(
                e.id == key and e.kind == kind and e.text == text for e in state.entries
            ) or state.receipts.get(key) == _digest(kind, text)

        return await self._update(append, committed=committed)

    @_safe_errors
    async def get_pending_input(self) -> list[RunInputMessage]:
        """Read unread occurrences in order without removing them."""
        _, state = await self._read()
        return [entry.message() for entry in state.entries if not entry.applying]

    @staticmethod
    def _require_idle(state: _State) -> None:
        if state.owner is not None:
            raise UserError("An active run owns the distributed input queue.")
        if any(e.applying for e in state.entries):
            raise UserError("Unresolved input requires explicit recovery before continuing.")

    @_safe_errors
    async def take_pending_input(self) -> list[RunInputMessage]:
        """Drain an idle queue. For durable handoff, persist a snapshot before confirm_transfer."""

        operation = uuid4().hex
        snapshot: list[RunInputMessage] = []

        def take(state: _State) -> list[RunInputMessage]:
            snapshot.clear()
            self._require_idle(state)
            state.last_drain = operation
            snapshot.extend(e.message() for e in state.entries)
            state.settle({m.id for m in snapshot})
            return snapshot

        await self._claim()
        try:
            return await _await_queue_mutation(
                self._update(
                    take,
                    committed=lambda _, state: state.last_drain == operation,
                    on_conflict=snapshot.clear,
                )
            )
        except BaseException:
            self._interrupted = tuple(snapshot)
            raise
        finally:
            self._busy = False

    @_safe_errors
    async def confirm_transfer(self, message_ids: Sequence[str]) -> None:
        """Remove an exact saved prefix while the application excludes competing consumers."""
        prefix = list(message_ids)

        def confirm(state: _State) -> None:
            self._require_idle(state)
            if [e.id for e in state.entries[: len(prefix)]] != prefix:
                raise UserError("Pending input changed. Reconcile the saved transfer.")
            state.settle(set(prefix))

        await self._update(confirm, committed=_State.matches_exclusive_write)

    @_safe_errors
    async def inspect_recovery(self) -> RunInputRecovery:
        """Inspect outstanding work without changing ownership."""
        _, state = await self._read()
        return RunInputRecovery(
            state.generation,
            state.revision,
            state.owner is not None,
            tuple(e.message() for e in state.entries if not e.applying),
            tuple(e.message() for e in state.entries if e.applying),
            self._interrupted,
        )

    @_safe_errors
    async def recover(
        self,
        *,
        generation: int,
        revision: str,
        dispositions: Mapping[str, Literal["retry", "settle"]],
    ) -> None:
        """Revoke a stopped owner after independently reconciling every possible effect.

        Restrict this operation to authorized operators. Stop the old worker first. Queue
        ownership cannot fence a model, Session or tool. Never retry an unknown effect.
        """
        decisions = dict(dispositions)

        def repair(state: _State) -> None:
            if (state.generation, state.revision) != (generation, revision):
                raise UserError("Stale queue recovery snapshot.")
            if set(decisions) != {e.id for e in state.entries if e.applying} or any(
                d not in ("retry", "settle") for d in decisions.values()
            ):
                raise UserError("Resolve every uncertain message exactly once.")
            state.settle({k for k, d in decisions.items() if d == "settle"})
            for entry in state.entries:
                entry.applying = False
            state.generation += 1
            state.owner = state.request = None

        await self._update(repair)

    @asynccontextmanager
    async def consumer(self) -> AsyncIterator[None]:
        """Reserve one run. Drain the stream inside the context before publishing the answer."""
        from .run_internal.live_input import DistributedConsumer

        binding = DistributedConsumer(self)
        acquired = False

        def acquire(state: _State) -> None:
            self._require_idle(state)
            state.generation += 1
            state.owner = binding.owner

        async def reserve() -> None:
            nonlocal acquired
            await self._update(acquire, committed=lambda _, state: state.owner == binding.owner)
            acquired = True

        failed = True
        try:
            await self._claim()
        except BaseException:
            binding = cast(Any, None)
            self = cast(Any, None)
            raise
        try:
            await _await_queue_mutation(reserve())
            self._consumer = binding
            yield
            failed = False
        finally:
            self._consumer = None
            try:
                if acquired:
                    try:
                        await _await_queue_mutation(binding.close())
                    except BaseException:
                        self._interrupted = binding.handoff
                        if not failed:
                            raise
            finally:
                self._busy = False
                # The async generator frame can escape on a storage failure.
                binding = cast(Any, None)
                self = cast(Any, None)

    def _bind(self) -> DistributedConsumer:
        binding = self._consumer
        if binding is None:
            raise UserError("Wrap run_streamed and its events in async with queue.consumer().")
        binding.start()
        return binding
