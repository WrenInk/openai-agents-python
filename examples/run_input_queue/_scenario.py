"""Drive the same public Runner scenario with each queue implementation."""

from __future__ import annotations

import asyncio
import sys

from agents import Agent, DistributedRunInputQueue, LocalRunInputQueue, RunConfig, Runner
from agents.testing import ModelCall, ModelStep, ScriptedModel, assistant_message

ROOM = "Include Room 2."
TIME = "Start at 7 PM."


async def send(queue: DistributedRunInputQueue, action: str) -> None:
    if action == "add":
        await queue.add_input(ROOM, message_id="room")
    else:
        await queue.steer(TIME, message_id="time")


async def check_storage(queue: DistributedRunInputQueue, other: DistributedRunInputQueue) -> None:
    """Check absence, competing inserts, binary replacement and isolation on fresh keys."""
    assert await queue.load() is None
    values = (b"\x00first", b"\xffsecond")
    winners = await asyncio.gather(*(queue.compare_and_swap(None, value) for value in values))
    assert sum(winners) == 1
    current = values[winners.index(True)]
    assert await queue.load() == current
    assert await other.load() is None
    assert await queue.compare_and_swap(current, b"next")
    assert not await queue.compare_and_swap(current, b"stale")
    assert await queue.load() == b"next"


async def demo(
    queue: LocalRunInputQueue | DistributedRunInputQueue,
    streamed: bool,
    sender: tuple[str, ...] = (),
) -> None:
    started = asyncio.Event()
    interrupted = asyncio.Event()

    async def submit(action: str) -> None:
        if isinstance(queue, LocalRunInputQueue):
            if action == "add":
                queue.add_input(ROOM)
            else:
                queue.steer(TIME)
            return
        child = await asyncio.create_subprocess_exec(sys.executable, "-m", *sender, action)
        try:
            if await child.wait():
                raise RuntimeError("Sender failed")
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()

    async def first(call: ModelCall) -> ModelStep:
        await submit("add")
        return ModelStep(output=[assistant_message("Meeting at 6 PM.", item_id="first")])

    async def second(call: ModelCall) -> ModelStep:
        assert call.input[-1] == {"role": "user", "content": ROOM}
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            interrupted.set()
        raise AssertionError("Expected a correction")

    answer = "Meeting at 7 PM in Room 2."
    model = ScriptedModel(
        [ModelStep.respond(first), ModelStep.respond(second), [assistant_message(answer)]]
    )
    agent = Agent(name="Editor", model=model)
    config = RunConfig(input_queue=queue, tracing_disabled=True)

    async def run() -> str:
        if not streamed:
            result = await Runner.run(agent, "Announce the meeting.", run_config=config)
            return str(result.final_output)
        stream = Runner.run_streamed(agent, "Announce the meeting.", run_config=config)
        async for _ in stream.stream_events():
            pass
        return str(stream.final_output)

    async def correct() -> None:
        await started.wait()
        await submit("steer")

    async def exercise() -> str:
        update = asyncio.create_task(correct())
        try:
            output = await run()
            await update
            return output
        finally:
            if not update.done():
                update.cancel()
            await asyncio.gather(update, return_exceptions=True)

    if isinstance(queue, DistributedRunInputQueue):
        if streamed:
            async with queue.consumer():
                output = await exercise()
        else:
            output = await exercise()
        status = await queue.inspect_recovery()
        assert not status.active and not status.pending and not status.applying
        async with queue.consumer():
            pass
    else:
        output = await exercise()
        assert queue.take_pending_input() == []
    assert output == answer and interrupted.is_set() and len(model.calls) == 3
    assert model.calls[-1].input[-2:] == [{"role": "user", "content": s} for s in (ROOM, TIME)]
    print("streamed" if streamed else "regular", output)
