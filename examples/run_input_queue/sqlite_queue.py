"""Use a local SQLite file from separate processes on one machine."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agents import DistributedRunInputQueue
from agents.memory import await_session_mutation

from ._scenario import check_storage, demo, send


class SQLiteRunInputQueue(DistributedRunInputQueue):
    def __init__(self, path: Path, run_id: str):
        super().__init__()
        self.path = path
        self.run_id = run_id

    def _read_record(self) -> bytes | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT record FROM queues WHERE id = ?", (self.run_id,)).fetchone()
            return None if row is None else bytes(row[0])

    async def load(self) -> bytes | None:
        # Cancelling the await cannot stop an SQLite operation already running on a thread.
        return await await_session_mutation(asyncio.to_thread(self._read_record))

    def _write(self, expected: bytes | None, replacement: bytes) -> bool:
        with closing(sqlite3.connect(self.path)) as db, db:
            if expected is None:
                cursor = db.execute(
                    "INSERT INTO queues VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                    (self.run_id, replacement),
                )
            else:
                cursor = db.execute(
                    "UPDATE queues SET record = ? WHERE id = ? AND record = ?",
                    (replacement, self.run_id, expected),
                )
            return cursor.rowcount == 1

    async def compare_and_swap(self, expected: bytes | None, replacement: bytes) -> bool:
        return await await_session_mutation(asyncio.to_thread(self._write, expected, replacement))


async def main() -> None:
    if len(sys.argv) == 4:
        await send(SQLiteRunInputQueue(Path(sys.argv[1]), sys.argv[2]), sys.argv[3])
        return
    with TemporaryDirectory() as directory:
        path = Path(directory) / "example.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE queues (id TEXT PRIMARY KEY, record BLOB NOT NULL)")
        await check_storage(SQLiteRunInputQueue(path, "probe"), SQLiteRunInputQueue(path, "other"))
        for streamed in (False, True):
            run_id = f"demo-{streamed}"
            queue = SQLiteRunInputQueue(path, run_id)
            sender = ("examples.run_input_queue.sqlite_queue", str(path), run_id)
            await asyncio.wait_for(demo(queue, streamed, sender), 30)


if __name__ == "__main__":
    asyncio.run(main())
