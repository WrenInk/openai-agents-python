# Send input to a running agent

Run these modules from the repository root. Each uses a scripted model, disables tracing and needs no OpenAI credentials.

```sh
uv run python -m examples.run_input_queue.local
uv run python -m examples.run_input_queue.sqlite_queue
uv run --extra redis python -m examples.run_input_queue.redis_queue
```

The Redis example needs a disposable, writable Redis server that supports Lua. Set `QUEUE_REDIS_URL` to override the default `redis://127.0.0.1:6379`. The demo creates unique keys and removes them after use. SQLite uses a temporary file on one host. Keep that file off network filesystems.

Each example runs both `Runner.run` and `Runner.run_streamed`. A follow-up adds Room 2 without interrupting the first answer. A correction interrupts the second request. Both messages reach the replacement request in order, and the program prints `Meeting at 7 PM in Room 2.` twice. SQLite and Redis also check conditional writes and use a separate sender process for each update.

## Choose a queue

The default `RunConfig.input_queue=None` performs no queue I/O. On one event loop, use `LocalRunInputQueue()` (also exported as `RunInputQueue`). Its `add_input`, `steer`, `pending_input` property and `take_pending_input` stay synchronous.

For producers on other workers, bind a `DistributedRunInputQueue` subclass to one authorized tenant and run. Call `super().__init__()` and implement two async methods. `load()` reads the latest committed bytes or returns `None` for an absent record. `compare_and_swap(expected, replacement)` atomically replaces an exact match, where `None` expects absence. Return `False` only on a definite conflict. Raise on errors or lost replies. Treat bytes as opaque and use bounded client timeouts. Keep injected clients open through cleanup.

Use binary Redis clients with transparent retries disabled on both workers. If a connection drops after Redis commits a conditional write, an automatic retry of the same Lua script can report a conflict and hide the original success. Ensure the URL and connection pool preserve these settings. The example checks the configured retry count without modifying the injected client.

```python
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

# Each worker owns its client and closes it after all queue operations finish.
sender_client = Redis.from_url(
    url, decode_responses=False, socket_timeout=5, retry=Retry(NoBackoff(), 0)
)
receiver_client = Redis.from_url(
    url, decode_responses=False, socket_timeout=5, retry=Retry(NoBackoff(), 0)
)

# The application authorizes both callers for the same run key.
sender = RedisRunInputQueue(sender_client, run_id)
await sender.add_input("Include Room 2.", message_id="room")
await sender.steer("Start at 7 PM.", message_id="time")
```

Submit updates while the receiver runs. Supply the same unique ID on retries. The SDK checks outstanding messages and the last 256 settled IDs. IDs accept 1 to 128 UTF-8 bytes. Both operations share a limit of 64 outstanding messages and 64 KiB of text. Limit each producer's rate. Protect the store, its backups and network traffic as conversation data. Only trusted code may write records. Disable eviction and expiration and never reuse a live key.

```python
queue = RedisRunInputQueue(receiver_client, run_id)
config = RunConfig(input_queue=queue)

# For a regular run the SDK acquires and releases ownership automatically.
result = await Runner.run(agent, prompt, run_config=config)

# Alternatively, acquire before starting a stream and consume it in the same scope.
async with queue.consumer():
    stream = Runner.run_streamed(agent, prompt, run_config=config)
    async for event in stream.stream_events():
        await handle(event)
```

One worker owns a run at a time. Follow-ups are read at eligible turn boundaries. A steer requests a best-effort interruption of the current safe request. The SDK polls during that request every 0.25 seconds by default (set `poll_interval` in the base constructor). It can read the entire record each time. Tools, approvals, turn limits, deadlines and model restrictions still apply. A late message can remain unread. Publish the final answer only after the run and cleanup finish.

## Resume and recover

Save a paused RunState and the trusted run key together. Open the same queue on resume. Unread entries stay outside RunState. A Session can already own a message even if model dispatch fails. Save a returned state before switching workers. The queue cannot make Session, model or tool effects exactly once.

To move unread items into a paused state, exclude competing consumers, check the remaining turns and deadline, and snapshot `await queue.get_pending_input()`. Stage each text with `state.add_input` only if the state allows it. Save the state and exact ordered IDs durably before `await queue.confirm_transfer(ids)`. Reconcile uncertain replies against that saved receipt before resuming. A crash after `take_pending_input()` can lose the drained items.

A crashed owner has no automatic expiry. Stop the old worker first. Only an authorized operator should call `snapshot = await queue.inspect_recovery()`. Reconcile every item in `snapshot.applying` with independent evidence. Use `"retry"` only for proven untouched IDs and `"settle"` for transferred IDs. Leave unknown outcomes blocked. Call `await queue.recover(generation=snapshot.generation, revision=snapshot.revision, dispositions=decisions)` with a decision for every applying ID. A stale snapshot fails. Never delete the record to release ownership.

If cancellation or an unknown write result interrupts a destructive drain or a regular result handoff, inspect `queue.interrupted_transfer` on the **same instance** before discarding it. These local candidates also appear in `(await queue.inspect_recovery()).interrupted`. They may already have a copy in storage. Reconcile by ID against the store and any saved state before using another instance. The affected instance refuses another consumer or drain while it holds these candidates. This fallback cannot survive a process crash. Use the durable prefix transfer above when that matters.
