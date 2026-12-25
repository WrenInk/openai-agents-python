"""Use the in-memory queue on a single event loop."""

import asyncio

from agents import LocalRunInputQueue

from ._scenario import demo


async def main() -> None:
    for streamed in (False, True):
        await asyncio.wait_for(demo(LocalRunInputQueue(), streamed), 10)


if __name__ == "__main__":
    asyncio.run(main())
