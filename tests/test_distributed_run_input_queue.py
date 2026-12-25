from __future__ import annotations

import asyncio
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import pytest

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    ModelRetrySettings,
    ModelSettings,
    RetryDecision,
    RetryPolicyContext,
    RunConfig,
    RunContextWrapper,
    RunHooks,
    Runner,
    RunState,
    TResponseInputItem,
    UserError,
)
from agents.decorators import input_guardrail
from agents.run_input_queue import DistributedRunInputQueue
from agents.testing import ModelCall, ModelStep, ScriptedModel, assistant_message
from examples.run_input_queue.sqlite_queue import SQLiteRunInputQueue
from tests.utils.simple_session import SimpleListSession


class Store(DistributedRunInputQueue):
    """Expose exact CAS conflicts and lost write replies independently of the model."""

    def __init__(self, records: list[bytes | None]) -> None:
        super().__init__(poll_interval=0.001)
        self.records = records
        self.lose_reply = False

    async def load(self) -> bytes | None:
        return self.records[0]

    async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
        await asyncio.sleep(0)
        if self.records[0] != expected:
            return False
        self.records[0] = replacement
        if self.lose_reply:
            self.lose_reply = False
            raise ConnectionError("Private write details")
        return True


@pytest.mark.asyncio
async def test_message_id_uses_string_value_across_storage_round_trip() -> None:
    from enum import Enum

    class Reply(str, Enum):
        YES = "yes"

    sender = Store([None])
    other = Store(sender.records)
    await sender.add_input(Reply.YES, message_id="answer")
    await other.add_input("yes", message_id="answer")
    await sender.add_input(Reply.YES, message_id="answer")
    assert [m.text for m in await other.take_pending_input()] == ["yes"]
    await sender.add_input(Reply.YES, message_id="answer")
    assert await other.get_pending_input() == []
    with pytest.raises(UserError, match="different"):
        await other.add_input("Reply.YES", message_id="answer")


@pytest.mark.asyncio
async def test_concurrent_producers_and_transfer() -> None:
    a = Store([None])
    b = Store(a.records)
    await asyncio.gather(a.add_input("Same", message_id="a"), b.add_input("Same", message_id="b"))
    snapshot = await a.get_pending_input()
    assert [(m.sequence, m.id) for m in snapshot] == [(1, "a"), (2, "b")]
    b.lose_reply = True
    await b.steer("Later", message_id="c")
    with pytest.raises(UserError, match="changed"):
        await a.confirm_transfer(["b"])
    await a.confirm_transfer(["a", "b"])
    assert await b.add_input("Same", message_id="a") == "a"
    with pytest.raises(UserError, match="different"):
        await b.steer("Same", message_id="a")
    assert [m.id for m in await a.take_pending_input()] == ["c"]
    assert await a.get_pending_input() == []


@pytest.mark.asyncio
async def test_quota_and_invalid_record() -> None:
    a = Store([None])
    await a.add_input("é" * 32768)
    with pytest.raises(UserError, match="64 KiB"):
        await a.steer("X")
    a.records[0] = b"private invalid content"
    with pytest.raises(UserError) as exc:
        await a.get_pending_input()
    assert exc.value.__context__ is None
    assert "private" not in str(exc.value)


async def run_queue(
    queue: Store,
    agent: Agent[Any],
    stream: bool,
    prompt: str | RunState[Any] = "Start",
    **options: Any,
) -> Any:
    config = RunConfig(input_queue=queue, tracing_disabled=True)
    if not stream:
        return await Runner.run(agent, prompt, run_config=config, **options)
    async with queue.consumer():
        result = Runner.run_streamed(agent, prompt, run_config=config, **options)
        async for _ in result.stream_events():
            pass
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_stream_joins_poll_before_releasing_consumer(cancel: bool) -> None:
    # Hold a real poll open while the application drains the stream inside its consumer scope.
    polling = asyncio.Event()
    joined = asyncio.Event()
    fail = asyncio.Event()

    class BlockedRead(Store):
        block = False

        async def load(self) -> bytes | None:
            if self.block:
                self.block = False
                polling.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    joined.set()
            return await super().load()

    queue = BlockedRead([None])
    sender = Store(queue.records)

    async def request(call: ModelCall) -> ModelStep:
        queue.block = True
        await fail.wait()
        raise RuntimeError("Model failed")

    model = ScriptedModel([ModelStep.respond(request)])
    async with queue.consumer():
        stream = Runner.run_streamed(
            Agent(name="Editor", model=model),
            "Start",
            run_config=RunConfig(input_queue=queue, tracing_disabled=True),
        )

        async def drain() -> None:
            async for _ in stream.stream_events():
                pass

        await asyncio.wait_for(polling.wait(), 5)
        if cancel:
            stream.cancel()
            await asyncio.wait_for(drain(), 5)
        else:
            fail.set()
            with pytest.raises(RuntimeError, match="Model failed"):
                await asyncio.wait_for(drain(), 5)
        assert joined.is_set()
        assert (await sender.inspect_recovery()).active
    assert not (await sender.inspect_recovery()).active


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("server", [True, False])
async def test_followup_then_interrupt(stream: bool, server: bool) -> None:
    owner = Store([None])
    sender = Store(owner.records)
    first = "Include Room 2"
    second = "Use 7 PM"
    closed = asyncio.Event()

    async def answer(call: ModelCall) -> ModelStep:
        await sender.add_input(first)
        return ModelStep(output=[assistant_message("First")], response_id="r1")

    async def interrupt(call: ModelCall) -> ModelStep:
        await sender.steer(second)
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()
        raise AssertionError

    model = ScriptedModel(
        [ModelStep.respond(answer), ModelStep.respond(interrupt), [assistant_message("Updated")]]
    )
    session = None if server else SimpleListSession()
    result = await asyncio.wait_for(
        run_queue(
            owner,
            Agent(name="Editor", model=model),
            stream,
            session=session,
            auto_previous_response_id=server,
        ),
        5,
    )
    assert closed.is_set()
    assert result.final_output == "Updated"
    assert len(model.calls) == 3
    expected = [{"role": "user", "content": t} for t in (first, second)]
    assert model.calls[-1].input[-2:] == expected
    if session:
        assert (await session.get_items())[2:4] == expected
    status = await sender.inspect_recovery()
    assert not status.active and not status.applying and not status.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_guardrail_batch_and_arrival(stream: bool) -> None:
    owner = Store([None])
    sender = Store(owner.records)
    await sender.add_input("A")
    await sender.add_input("B")

    @input_guardrail(run_in_parallel=False)
    async def check(
        context: RunContextWrapper[Any], agent: Agent[Any], data: str | list[TResponseInputItem]
    ) -> GuardrailFunctionOutput:
        rejected = isinstance(data, list) and len(data) == 2
        if rejected:
            await sender.add_input("C")
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=rejected)

    model = ScriptedModel([[assistant_message("First")]])
    agent = Agent(name="Writer", model=model, input_guardrails=[check])
    with pytest.raises(InputGuardrailTripwireTriggered):
        await run_queue(owner, agent, stream)
    assert len(model.calls) == 1
    assert [m.text for m in await sender.take_pending_input()] == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_stream_reservation_and_stale_cleanup() -> None:
    a = Store([None])
    b = Store(a.records)
    agent = Agent(name="Writer", model=ScriptedModel([]))

    def reject(queue: Store, message: str) -> None:
        import traceback

        with pytest.raises(UserError, match=message) as exc:
            Runner.run_streamed(agent, "Start", run_config={"input_queue": queue})
        assert exc.value.__context__ is None
        for frame, _ in traceback.walk_tb(exc.value.__traceback__):
            if "/src/agents/" in frame.f_code.co_filename:
                assert not {"binding", "configured_queue", "run_config", "kwargs"} & set(
                    frame.f_locals
                )
                assert all(value is not queue for value in frame.f_locals.values())

    reject(a, "consumer")
    async with b.consumer():
        await assert_busy_is_redacted(b)
        with pytest.raises(UserError, match="active run"):
            await run_queue(a, agent, False)
        with pytest.raises(UserError, match="active run"):
            await a.take_pending_input()
        stream = Runner.run_streamed(agent, "Start", run_config={"input_queue": b})
        reject(b, "reserved")
        assert (await a.inspect_recovery()).active
        stream.cancel()
    held = a.consumer()
    await held.__aenter__()
    frozen = await b.inspect_recovery()
    await b.recover(generation=frozen.generation, revision=frozen.revision, dispositions={})
    async with b.consumer():
        with pytest.raises(UserError, match="ownership changed"):
            await held.__aexit__(None, None, None)
        assert (await b.inspect_recovery()).active


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_uncertain_session_append_requires_reconciliation(stream: bool) -> None:
    class LostReply(SimpleListSession):
        async def add_items(self, items: list[TResponseInputItem]) -> None:
            await super().add_items(items)
            if items == [{"role": "user", "content": "Later"}]:
                raise ConnectionError("Lost reply")

    queue = Store([None])
    session = LostReply()
    agent = Agent(name="Worker", model=ScriptedModel([[assistant_message("Answer")]]))
    await queue.add_input("Later", message_id="update")
    with pytest.raises(ConnectionError):
        await run_queue(queue, agent, stream, session=session)
    snapshot = await queue.inspect_recovery()
    assert [m.id for m in snapshot.applying] == ["update"]
    assert (await session.get_items())[-1] == {"role": "user", "content": "Later"}
    with pytest.raises(UserError, match="recovery"):
        await run_queue(queue, agent, stream)
    await queue.recover(
        generation=snapshot.generation,
        revision=snapshot.revision,
        dispositions={"update": "settle"},
    )
    await queue.add_input("Later", message_id="update")
    assert not await queue.get_pending_input()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_late_steer_does_not_retarget_after_conflict(stream: bool) -> None:
    read = asyncio.Event()
    release = asyncio.Event()
    observed = asyncio.Event()

    class Delayed(Store):
        async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
            read.set()
            await release.wait()
            return await super().compare_and_swap(expected, replacement)

    class Watching(Store):
        async def load(self) -> bytes | None:
            data = await super().load()
            if data and b"Old correction" in data:
                observed.set()
            return data

    owner = Watching([None])
    delayed = Delayed(owner.records)
    tasks: list[asyncio.Task[str]] = []

    async def first(call: ModelCall) -> ModelStep:
        tasks.append(asyncio.create_task(delayed.steer("Old correction")))
        await read.wait()
        await owner.add_input("Follow up")
        return ModelStep(output=[assistant_message("First")])

    async def second(call: ModelCall) -> ModelStep:
        release.set()
        await tasks[0]
        await observed.wait()
        return ModelStep(output=[assistant_message("Second")])

    model = ScriptedModel(
        [ModelStep.respond(first), ModelStep.respond(second), [assistant_message("Third")]]
    )
    result = await asyncio.wait_for(run_queue(owner, Agent(name="A", model=model), stream), 5)
    assert result.final_output == "Third"
    assert model.calls[-1].input[-1] == {"role": "user", "content": "Old correction"}
    assert result.raw_responses[1].output[0].content[0].text == "Second"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("cancel_read", [False, True])
async def test_poll_error_stops_work_and_releases(stream: bool, cancel_read: bool) -> None:
    class Interrupted(Store):
        fail = False

        async def load(self) -> bytes | None:
            if self.fail:
                self.fail = False
                if cancel_read:
                    future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                    future.cancel()
                    await future
                raise ConnectionError("Private store details")
            return await super().load()

    queue = Interrupted([None])

    async def block(call: ModelCall) -> ModelStep:
        queue.fail = True
        await asyncio.Event().wait()
        raise AssertionError

    model = ScriptedModel([ModelStep.respond(block)])
    with pytest.raises(UserError, match="Cannot read"):
        await asyncio.wait_for(run_queue(queue, Agent(name="A", model=model), stream), 5)
    assert len(model.calls) == 1
    assert not (await queue.inspect_recovery()).active


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("copy", [True, False])
async def test_server_receipt_for_only_second_occurrence(stream: bool, copy: bool) -> None:
    from agents.run import CallModelData, ModelInputData

    owner = Store([None])
    for key in ("a", "b"):
        await owner.add_input("Same", message_id=key)

    def forward(data: CallModelData[Any]) -> ModelInputData:
        items = data.model_data.input
        if len(items) >= 2 and items[-1] == items[-2]:
            items[:] = [items[-1].copy() if copy else items[-1]]
        return data.model_data

    class LaterFailure(Exception):
        pass

    class FailAfterReceipt(RunHooks[Any]):
        async def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
            if len(model.calls) == 2:
                raise LaterFailure

    model = ScriptedModel(
        [
            ModelStep(output=[assistant_message("First")], response_id="r1"),
            ModelStep(output=[assistant_message("Second")], response_id="r2"),
        ]
    )
    config = RunConfig(input_queue=owner, tracing_disabled=True, call_model_input_filter=forward)
    agent = Agent(name="A", model=model)
    with pytest.raises(UserError if copy else LaterFailure, match="ambiguous" if copy else None):
        if stream:
            async with owner.consumer():
                result = Runner.run_streamed(
                    agent,
                    "Start",
                    run_config=config,
                    auto_previous_response_id=True,
                    hooks=FailAfterReceipt(),
                )
                async for _ in result.stream_events():
                    pass
        else:
            await Runner.run(
                agent,
                "Start",
                run_config=config,
                auto_previous_response_id=True,
                hooks=FailAfterReceipt(),
            )
    if copy:
        assert len(model.calls) == 1
        assert [m.id for m in (await owner.inspect_recovery()).applying] == ["a", "b"]
        return
    assert model.calls[-1].input == [{"role": "user", "content": "Same"}]
    status = await owner.inspect_recovery()
    assert [m.id for m in status.applying] == ["a"]
    await owner.recover(
        generation=status.generation, revision=status.revision, dispositions={"a": "retry"}
    )
    assert [m.id for m in await owner.take_pending_input()] == ["a"]


class SuspendedWrite(Store):
    """Hold the reply after a specific committed transition."""

    def __init__(self, records: list[bytes | None], phase: str) -> None:
        super().__init__(records)
        self.phase = phase
        self.committed = asyncio.Event()
        self.resume = asyncio.Event()
        self.fail = False

    async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
        import json

        applied = await super().compare_and_swap(expected, replacement)
        if applied and not self.committed.is_set():
            state = json.loads(replacement)
            if (
                self.phase == "arm"
                and state["request"]
                and state["entries"]
                and expected is not None
                and not json.loads(expected)["request"]
                or self.phase == "drain"
                and state["last_drain"]
                or self.phase == "stage"
                and any(e["applying"] for e in state["entries"])
                or self.phase == "acquire"
                and state["owner"]
                and not state["request"]
                or self.phase == "transfer"
                and state["receipts"]
                and not state["owner"]
                or self.phase == "accept"
                and state["receipts"]
                and state["owner"]
                or self.phase == "release"
                and state["generation"]
                and not state["owner"]
            ):
                self.committed.set()
                await self.resume.wait()
                if self.fail:
                    raise ConnectionError("Lost reply")
        return applied


@pytest.mark.asyncio
async def test_confirm_transfer_reconciles_lost_reply_after_append() -> None:
    owner = SuspendedWrite([None], "transfer")
    sender = Store(owner.records)
    await sender.add_input("First", message_id="a")
    task = asyncio.create_task(owner.confirm_transfer(["a"]))
    await asyncio.wait_for(owner.committed.wait(), 5)
    await sender.add_input("Later", message_id="b")
    owner.fail = True
    owner.resume.set()
    await task
    await sender.add_input("First", message_id="a")
    assert [m.id for m in await sender.get_pending_input()] == ["b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_final_turn_does_not_arm_another_request(stream: bool) -> None:
    import json

    class OneRequest(Store):
        armed = False

        async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
            if json.loads(replacement)["request"] is not None:
                if self.armed:
                    raise ConnectionError("Unexpected second request")
                self.armed = True
            return await super().compare_and_swap(expected, replacement)

    owner = OneRequest([None])
    sender = Store(owner.records)

    async def answer(call: ModelCall) -> ModelStep:
        await sender.add_input("Later", message_id="b")
        return ModelStep(output=[assistant_message("Done")])

    model = ScriptedModel([ModelStep.respond(answer)])
    result = await run_queue(owner, Agent(name="Editor", model=model), stream, max_turns=1)
    assert result.final_output == "Done"
    assert [m.id for m in await sender.get_pending_input()] == ["b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_lost_acceptance_reply_during_append(stream: bool) -> None:
    owner = SuspendedWrite([None], "accept")
    sender = Store(owner.records)
    await sender.add_input("First", message_id="a")
    model = ScriptedModel(
        [
            ModelStep(output=[assistant_message(text)], response_id=f"r{i}")
            for i, text in enumerate(["Initial", "Updated", "Final"])
        ]
    )
    agent = Agent(name="Editor", model=model)
    task = asyncio.create_task(run_queue(owner, agent, stream, auto_previous_response_id=True))
    await asyncio.wait_for(owner.committed.wait(), 5)
    await sender.add_input("Later", message_id="b")
    owner.fail = True
    owner.resume.set()
    result = await asyncio.wait_for(task, 5)
    assert result.final_output == "Final"
    assert len(model.calls) == 3
    assert model.calls[1].input[-1] == {"role": "user", "content": "First"}
    assert model.calls[2].input[-1] == {"role": "user", "content": "Later"}
    assert await sender.add_input("First", message_id="a") == "a"
    assert await sender.add_input("Later", message_id="b") == "b"
    assert await sender.get_pending_input() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_owner", [False, True])
async def test_lost_release_reply_checks_generation(replace_owner: bool) -> None:
    owner = SuspendedWrite([None], "release")
    sender = Store(owner.records)
    agent = Agent(name="Editor", model=ScriptedModel([[assistant_message("Done")]]))
    task = asyncio.create_task(run_queue(owner, agent, False))
    await asyncio.wait_for(owner.committed.wait(), 5)
    if replace_owner:
        # A new generation can finish and leave the same idle state.
        async with sender.consumer():
            pass
    await sender.add_input("Later", message_id="b")
    owner.fail = True
    owner.resume.set()
    if replace_owner:
        with pytest.raises(UserError, match="outcome unknown"):
            await task
    else:
        assert (await task).final_output == "Done"
    assert [entry.id for entry in await sender.get_pending_input()] == ["b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lost", [False, True])
async def test_interrupted_drain_preserves_caller_snapshot(lost: bool) -> None:
    owner = SuspendedWrite([None], "drain")
    other = Store(owner.records)
    await other.add_input("First", message_id="a")
    task = asyncio.create_task(owner.take_pending_input())
    await asyncio.wait_for(owner.committed.wait(), 5)
    await other.add_input("Later", message_id="b")
    if lost:
        owner.fail = True
        assert [m.id for m in await other.take_pending_input()] == ["b"]
    else:
        task.cancel()
    owner.resume.set()
    with pytest.raises(UserError if lost else asyncio.CancelledError):
        await task
    assert [(m.id, m.text) for m in owner.interrupted_transfer] == [("a", "First")]
    assert (await owner.inspect_recovery()).interrupted == owner.interrupted_transfer
    await assert_busy_is_redacted(owner)
    with pytest.raises(UserError, match="interrupted_transfer"):
        await owner.take_pending_input()
    assert [m.id for m in await other.get_pending_input()] == ([] if lost else ["b"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["after_turn", "immediate"])
async def test_stop_during_intent_returns_untouched_prefix(
    mode: Literal["after_turn", "immediate"],
) -> None:
    owner = SuspendedWrite([None], "stage")
    other = Store(owner.records)
    await other.add_input("First")
    model = ScriptedModel([[assistant_message("Answer")]])
    async with owner.consumer():
        stream = Runner.run_streamed(
            Agent(name="A", model=model),
            "Start",
            run_config=RunConfig(input_queue=owner, tracing_disabled=True),
        )
        await asyncio.wait_for(owner.committed.wait(), 5)
        await other.add_input("Later")
        stream.cancel(mode=mode)
        owner.resume.set()
        async for _ in stream.stream_events():
            pass
    assert len(model.calls) == 1
    assert [m.text for m in await other.get_pending_input()] == ["First", "Later"]
    async with other.consumer():
        pass


@pytest.mark.asyncio
async def test_cancelled_reader_keeps_owner_until_sandbox_cleanup() -> None:
    from agents.sandbox import Manifest, SandboxAgent
    from tests.sandbox._runtime_fakes import _FakeClient, _FakeSession, _sandbox_run_config
    from tests.utils.run_cancellation import assert_still_waiting

    # The runner must own the session so that a real pre-stop hook gates its release.
    client = _FakeClient(_FakeSession(Manifest()))
    started = asyncio.Event()
    saving = asyncio.Event()
    resume = asyncio.Event()

    async def before_stop() -> None:
        saving.set()
        await resume.wait()

    async def request(call: ModelCall) -> ModelStep:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    client.session.register_pre_stop_hook(before_stop)
    owner = Store([None])
    other = Store(owner.records)
    config = _sandbox_run_config(client)
    config.tracing_disabled = True
    config.input_queue = owner
    agent = SandboxAgent(name="Editor", model=ScriptedModel([ModelStep.respond(request)]))

    async def read() -> None:
        async with owner.consumer():
            stream = Runner.run_streamed(agent, "Start", run_config=config)
            async for _ in stream.stream_events():
                pass

    reader = asyncio.create_task(read())
    try:
        await asyncio.wait_for(started.wait(), 5)
        reader.cancel()
        await asyncio.wait_for(saving.wait(), 5)
        await assert_still_waiting(reader)
        with pytest.raises(UserError, match="active run"):
            async with other.consumer():
                pytest.fail("The old worker is still saving")
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await reader
    assert client.inner_session.shutdown_calls == 1
    async with other.consumer():
        assert (await other.inspect_recovery()).active


def assert_ownership_cancellation_redacted(error: asyncio.CancelledError, queue: Store) -> None:
    import traceback

    from agents.run_internal.live_input import DistributedConsumer

    assert error.__cause__ is None and error.__context__ is None
    for frame, _ in traceback.walk_tb(error.__traceback__):
        if frame.f_globals.get("__name__", "").startswith("agents."):
            assert not any(
                value is queue or isinstance(value, DistributedConsumer)
                for value in frame.f_locals.values()
            )


@pytest.mark.asyncio
async def test_cancelled_acquisition_releases_and_detaches_queue() -> None:
    owner = SuspendedWrite([None], "acquire")
    model = ScriptedModel([[assistant_message("Unused")]])
    task = asyncio.create_task(run_queue(owner, Agent(name="A", model=model), False))
    await asyncio.wait_for(owner.committed.wait(), 5)
    task.cancel()
    owner.resume.set()
    with pytest.raises(asyncio.CancelledError) as exc:
        await task
    assert_ownership_cancellation_redacted(exc.value, owner)
    assert not model.calls
    assert not (await owner.inspect_recovery()).active


@pytest.mark.asyncio
async def test_interrupted_result_handoff_keeps_only_omitted_input() -> None:
    owner = SuspendedWrite([None], "release")
    other = Store(owner.records)
    await other.add_input("Hold")
    await other.add_input("Send")
    model = ScriptedModel(
        [ModelStep(output=[assistant_message("Done")], response_id=rid) for rid in ("a", "b")]
    )

    class Hooks(RunHooks[Any]):
        async def on_llm_start(
            self,
            context: RunContextWrapper[Any],
            agent: Agent[Any],
            system_prompt: str | None,
            input_items: list[TResponseInputItem],
        ) -> None:
            if model.calls:
                del input_items[0]

    task = asyncio.create_task(
        run_queue(
            owner,
            Agent(name="A", model=model),
            False,
            auto_previous_response_id=True,
            hooks=Hooks(),
        )
    )
    await asyncio.wait_for(owner.committed.wait(), 5)
    task.cancel()
    await other.add_input("Later")
    owner.resume.set()
    with pytest.raises(asyncio.CancelledError) as exc:
        await task
    assert_ownership_cancellation_redacted(exc.value, owner)
    assert model.calls[-1].input == [{"role": "user", "content": "Send"}]
    recovery = await owner.inspect_recovery()
    assert [m.text for m in recovery.interrupted] == ["Hold"]
    assert [m.text for m in recovery.pending] == ["Later"]


@pytest.mark.asyncio
async def test_missing_durable_fields_never_reset_to_defaults() -> None:
    import json

    owner = Store([None])
    await owner.add_input("Private data")
    raw = owner.records[0]
    assert raw is not None
    for field in ("applying", "owner", "entries", "receipts"):
        record = json.loads(raw)
        if field == "applying":
            del record["entries"][0][field]
        else:
            del record[field]
        corrupt = json.dumps(record).encode()
        owner.records[0] = corrupt
        with pytest.raises(UserError, match="Cannot read"):
            await owner.add_input("Another")
        assert owner.records[0] == corrupt


@pytest.mark.asyncio
async def test_queue_errors_do_not_keep_input_or_record_frames() -> None:
    import traceback

    secret = "private-marker"
    queue = Store([None])
    for value in (None, secret.encode() + b"\xff"):
        queue.records[0] = value
        with pytest.raises(UserError) as exc:
            await queue.add_input(secret + ("\ud800" if not value else ""))
        assert exc.value.__context__ is None
        assert secret not in str(exc.value)
        for frame, _ in traceback.walk_tb(exc.value.__traceback__):
            if frame.f_code.co_filename.endswith("/run_input_queue.py"):
                assert secret not in repr(frame.f_locals)
                assert "self" not in frame.f_locals


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_approval_resume_on_another_worker(stream: bool) -> None:
    from agents.decorators import tool
    from tests.test_responses import get_function_tool_call

    owner = Store([None])
    sender = Store(owner.records)
    effects: list[str] = []

    @tool(needs_approval=True)
    async def check() -> str:
        effects.append("checked")
        return "ok"

    async def approval(call: ModelCall) -> ModelStep:
        await sender.add_input("Show details")
        return ModelStep(output=[get_function_tool_call("check", "{}", "check_id")])

    model = ScriptedModel([ModelStep.respond(approval), [assistant_message("Done")]])
    agent = Agent(name="A", model=model, tools=[check])
    paused = await run_queue(owner, agent, stream)
    saved = paused.to_state().to_string()
    assert "Show details" not in saved and not effects
    state = await RunState.from_string(agent, saved)
    state.approve(state.get_interruptions()[0])
    state.add_input("Approved")
    result = await run_queue(sender, agent, not stream, state)
    assert result.final_output == "Done" and effects == ["checked"]
    assert model.calls[-1].input[-2:] == [
        {"role": "user", "content": text} for text in ("Approved", "Show details")
    ]
    assert not await owner.get_pending_input()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_defer_leaves_followup_unread(stream: bool) -> None:
    class Deferred(ScriptedModel):
        def get_live_input_mode(self) -> Literal["defer"]:
            return "defer"

    owner = Store([None])
    await owner.steer("Follow up")
    agent = Agent(name="A", model=Deferred([[assistant_message("Done")]]))
    result = await run_queue(owner, agent, stream)
    assert result.final_output == "Done"
    assert [m.text for m in await owner.take_pending_input()] == ["Follow up"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_steer_before_session_load_finishes(stream: bool) -> None:
    owner = Store([None])
    sender = Store(owner.records)
    loading, release = asyncio.Event(), asyncio.Event()

    class Loading(SimpleListSession):
        async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
            loading.set()
            await release.wait()
            return await super().get_items(limit)

    model = ScriptedModel([[assistant_message("Cancelled")]])
    task = asyncio.create_task(
        run_queue(owner, Agent(name="A", model=model), stream, session=Loading())
    )
    try:
        await asyncio.wait_for(loading.wait(), 5)
        await sender.steer("Cancel the update")
    finally:
        release.set()
    result = await asyncio.wait_for(task, 5)
    assert result.final_output == "Cancelled"
    assert len(model.calls) == result.context_wrapper.usage.requests == 1
    assert model.calls[0].input == [
        {"role": "user", "content": s} for s in ("Start", "Cancel the update")
    ]
    assert await owner.get_pending_input() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("primary", [False, True])
async def test_cleanup_does_not_replace_primary_error(primary: bool) -> None:
    import json

    class Failure(Store):
        failed = False

        async def load(self) -> bytes | None:
            record = await super().load()
            if primary and record and not self.failed and json.loads(record)["request"]:
                self.failed = True
                raise ConnectionError("Private read")
            return record

        async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
            if json.loads(replacement)["owner"] is None:
                raise ConnectionError("Private release")
            return await super().compare_and_swap(expected, replacement)

    owner = Failure([None])
    model = ScriptedModel([[assistant_message("Done")]])
    with pytest.raises(UserError, match="Cannot read" if primary else "outcome unknown") as exc:
        await run_queue(owner, Agent(name="A", model=model), False)
    assert len(model.calls) == (0 if primary else 1)
    assert exc.value.__context__ is None and exc.value.__cause__ is None


@pytest.mark.asyncio
async def test_cancelled_producer_drops_storage_traceback() -> None:
    import traceback

    started = asyncio.Event()

    class Blocked(Store):
        async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError

    queue = Store([None])
    await queue.add_input("private-record")
    sender = Blocked(queue.records)
    task = asyncio.create_task(sender.steer("private-update"))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as exc:
        await task
    assert exc.value.__context__ is None and exc.value.__cause__ is None
    for frame, _ in traceback.walk_tb(exc.value.__traceback__):
        assert frame.f_code.co_name not in ("compare_and_swap", "_update", "_enqueue")
        if frame.f_code.co_filename.endswith("/run_input_queue.py"):
            assert "private-" not in repr(frame.f_locals)


async def assert_busy_is_redacted(queue: Store) -> None:
    import traceback

    with pytest.raises(UserError) as exc:
        async with queue.consumer():
            pytest.fail("The previous operation still owns the instance")
    assert exc.value.__context__ is None
    for frame, _ in traceback.walk_tb(exc.value.__traceback__):
        if frame.f_code.co_filename.endswith("/run_input_queue.py"):
            assert all(value is not queue for value in frame.f_locals.values())
            assert frame.f_locals.get("binding") is None


@pytest.mark.asyncio
async def test_losing_drain_does_not_report_an_interrupted_transfer() -> None:
    winner = Store([None])
    await winner.add_input("First")

    class Loser(Store):
        first = True
        fail = False

        async def load(self) -> bytes | None:
            if self.fail:
                self.fail = False
                raise ConnectionError
            return await super().load()

        async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
            if self.first:
                self.first = False
                assert [m.text for m in await winner.take_pending_input()] == ["First"]
                self.fail = True
            return await super().compare_and_swap(expected, replacement)

    loser = Loser(winner.records)
    with pytest.raises(UserError, match="Cannot read"):
        await loser.take_pending_input()
    assert not loser.interrupted_transfer
    await winner.add_input("Second")
    assert [m.text for m in await loser.take_pending_input()] == ["Second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_defer_during_reservation_keeps_the_answer(stream: bool) -> None:
    class ChangingModel(ScriptedModel):
        deferred = False

        def get_live_input_mode(self) -> Literal["defer", "queue"]:
            return "defer" if self.deferred else "queue"

    owner = SuspendedWrite([None], "stage")
    sender = Store(owner.records)
    await sender.add_input("First")
    model = ChangingModel([[assistant_message("Done")]])
    session = SimpleListSession()
    task = asyncio.create_task(
        run_queue(owner, Agent(name="A", model=model), stream, session=session)
    )
    try:
        await asyncio.wait_for(owner.committed.wait(), 5)
        await sender.add_input("Later")
        model.deferred = True
    finally:
        owner.resume.set()
    result = await asyncio.wait_for(task, 5)
    assert result.final_output == "Done" and len(model.calls) == 1
    assert "First" not in str(await session.get_items())
    assert [m.text for m in await sender.take_pending_input()] == ["First", "Later"]


@pytest.mark.asyncio
async def test_stop_while_arming_handoff_skips_receiving_callbacks() -> None:
    from tests.test_responses import get_handoff_tool_call

    owner = SuspendedWrite([None], "arm")
    target = Agent(name="Target", model=ScriptedModel([]))
    seen: list[str] = []

    class Hooks(RunHooks[Any]):
        async def on_agent_start(self, context: Any, agent: Agent[Any]) -> None:
            seen.append(agent.name)

    async def transfer(call: ModelCall) -> ModelStep:
        await owner.add_input("Recipient")
        return ModelStep(output=[get_handoff_tool_call(target)])

    agent = Agent(
        name="Owner", model=ScriptedModel([ModelStep.respond(transfer)]), handoffs=[target]
    )
    async with owner.consumer():
        result = Runner.run_streamed(
            agent,
            "Start",
            run_config=RunConfig(input_queue=owner, tracing_disabled=True),
            hooks=Hooks(),
        )

        async def stop() -> None:
            await asyncio.wait_for(owner.committed.wait(), 5)
            result.cancel(mode="after_turn")
            owner.resume.set()

        task = asyncio.create_task(stop())
        async for _ in result.stream_events():
            pass
        await task
    assert seen == ["Owner"]
    assert [m.text for m in await owner.take_pending_input()] == ["Recipient"]


@pytest.mark.asyncio
async def test_cancelled_initial_storage_read_is_a_stream_failure() -> None:
    class Aborted(Store):
        abort = False

        async def load(self) -> bytes | None:
            if self.abort:
                self.abort = False
                raise asyncio.CancelledError
            return await super().load()

    owner = Aborted([None])
    async with owner.consumer():
        owner.abort = True
        result = Runner.run_streamed(
            Agent(name="A", model=ScriptedModel([])),
            "Start",
            run_config=RunConfig(input_queue=owner, tracing_disabled=True),
        )
        with pytest.raises(UserError, match="Cannot read"):
            async for _ in result.stream_events():
                pass
    assert not (await owner.inspect_recovery()).active


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_poll_failure_vetoes_retry_even_if_steering_becomes_unsafe(stream: bool) -> None:
    retrying, failed = asyncio.Event(), asyncio.Event()

    class FailedPoll(Store):
        async def load(self) -> bytes | None:
            if retrying.is_set() and not failed.is_set():
                failed.set()
                raise ConnectionError("Private storage failure")
            return await super().load()

    queue = FailedPoll([None])
    settings = ModelSettings(temperature=0.2)

    async def retry(context: RetryPolicyContext) -> RetryDecision:
        settings.extra_args = {"web_search_options": {}}
        retrying.set()
        await failed.wait()
        return RetryDecision(retry=True, delay=0.1)

    settings.retry = ModelRetrySettings(max_retries=1, policy=retry)
    model = ScriptedModel(
        [ModelStep.raise_error(ConnectionError("Retry")), [assistant_message("Unexpected")]]
    )
    agent = Agent(name="Worker", model=model, model_settings=settings)
    with pytest.raises(UserError, match="Cannot read"):
        await asyncio.wait_for(run_queue(queue, agent, stream), 5)
    assert failed.is_set() and len(model.calls) == 1
    assert not (await queue.inspect_recovery()).active


@pytest.mark.asyncio
async def test_sqlite_cancellation_waits_for_started_write(tmp_path: Path) -> None:
    path = tmp_path / "queue.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE queues (id TEXT PRIMARY KEY, record BLOB NOT NULL)")

    # Pause the real worker before its transaction while the event loop delivers cancellation.
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = threading.Event()

    class PausedWriter(SQLiteRunInputQueue):
        def _write(self, expected: bytes | None, replacement: bytes) -> bool:
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(timeout=10)
            return super()._write(expected, replacement)

    writer = PausedWriter(path, "run")
    reader = SQLiteRunInputQueue(path, "run")
    task = asyncio.create_task(writer.compare_and_swap(None, b"record"))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await reader.load() == b"record"
