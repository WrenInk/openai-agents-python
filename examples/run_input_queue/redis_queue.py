"""Use one Redis key per authorized run from independent Python processes."""

from __future__ import annotations

import asyncio
import os
import sys
from uuid import uuid4

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from agents import DistributedRunInputQueue

from ._scenario import check_storage, demo, send


class RedisRunInputQueue(DistributedRunInputQueue):
    """Use a binary client with transparent retries disabled, including for EVAL."""

    _CAS = """
    local current = redis.call('GET', KEYS[1])
    if ARGV[1] == 'absent' then
        if current then return 0 end
    elseif current ~= ARGV[2] then
        return 0
    end
    redis.call('SET', KEYS[1], ARGV[3])
    return 1
    """

    def __init__(self, client: Redis, run_id: str):
        super().__init__()
        retry = client.get_retry()
        if retry is None or retry.get_retries() != 0:
            raise ValueError("Configure the Redis client with retry=Retry(NoBackoff(), 0).")
        self.client = client
        self.key = f"run-input-example:{run_id}"

    async def load(self) -> bytes | None:
        data = await self.client.get(self.key)
        if isinstance(data, str):
            raise ValueError("Use a binary Redis client.")
        return data

    async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
        mode = "absent" if expected is None else "present"
        return (
            await self.client.eval(self._CAS, 1, self.key, mode, expected or b"", replacement) == 1
        )


async def main() -> None:
    async with Redis.from_url(
        os.getenv("QUEUE_REDIS_URL", "redis://127.0.0.1:6379"),
        decode_responses=False,
        socket_timeout=5,
        retry=Retry(NoBackoff(), 0),
    ) as client:
        if len(sys.argv) == 3:
            await send(RedisRunInputQueue(client, sys.argv[1]), sys.argv[2])
            return
        probe = RedisRunInputQueue(client, uuid4().hex)
        try:
            await check_storage(probe, RedisRunInputQueue(client, uuid4().hex))
        finally:
            await client.delete(probe.key)
        for streamed in (False, True):
            run_id = uuid4().hex
            queue = RedisRunInputQueue(client, run_id)
            sender = ("examples.run_input_queue.redis_queue", run_id)
            await asyncio.wait_for(demo(queue, streamed, sender), 30)
            await client.delete(queue.key)


if __name__ == "__main__":
    asyncio.run(main())
