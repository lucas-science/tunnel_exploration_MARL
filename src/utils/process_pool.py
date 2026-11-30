from __future__ import annotations

import multiprocessing as mp
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from typing import Any

MARGIN = 1.2


def available_memory() -> float:
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return float("inf")


def process_memory(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/smaps_rollup") as rollup:
            for line in rollup:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0.0


def _run(conn: Connection, initializer: Callable | None, initargs: tuple, fn: Callable, args: tuple) -> None:
    try:
        if initializer is not None:
            initializer(*initargs)
        conn.send((True, fn(*args)))
    except BaseException:
        conn.send((False, traceback.format_exc()))
    finally:
        conn.close()


@dataclass(eq=False)
class Task:
    fn: Callable
    args: tuple
    key: str
    process: mp.Process | None = None
    conn: Connection | None = None
    memory: float = 0.0


class ProcessPool:
    def __init__(
        self,
        workers: int,
        memory_fraction: float,
        initializer: Callable | None = None,
        initargs: tuple = (),
        preload: list[str] | None = None,
    ) -> None:
        self.context = mp.get_context("forkserver")
        self.context.set_forkserver_preload(preload or [])
        self.workers = workers
        launch = available_memory()
        self.budget = memory_fraction * launch
        self.floor = launch - self.budget
        self.initializer, self.initargs = initializer, initargs
        self.queue: deque[Task] = deque()
        self.running: list[Task] = []
        self.estimates: dict[str, float] = {}
        self.measured: set[str] = set()

    def __enter__(self) -> ProcessPool:
        return self

    def __exit__(self, *_) -> None:
        for task in self.running:
            task.process.terminate()
            task.process.join()

    def submit(self, fn: Callable, *args: Any, key: str | None = None) -> Task:
        task = Task(fn, args, key or fn.__qualname__)
        self.queue.append(task)
        return task

    def estimate(self, key: str) -> float:
        return self.estimates.get(key, self.budget / self.workers)

    def results(self, poll: float = 0.25, on_tick: Callable[[], None] | None = None) -> Iterator[tuple[Task, Any]]:
        while self.queue or self.running:
            while self.queue and self.fits(self.queue[0]):
                self.start(self.queue.popleft())
            ready = wait([task.conn for task in self.running], timeout=poll)
            self.sample()
            for task in [task for task in self.running if task.conn in ready]:
                yield task, self.finish(task)
            if on_tick is not None:
                on_tick()

    def fits(self, task: Task) -> bool:
        if not self.running:
            return True
        need = self.estimate(task.key)
        reserved = sum(max(self.estimate(t.key), t.memory) for t in self.running)
        growth = sum(max(0.0, self.estimate(t.key) - t.memory) for t in self.running)
        return (
            len(self.running) < self.workers
            and reserved + need <= self.budget
            and available_memory() - growth - need >= self.floor
        )

    def start(self, task: Task) -> None:
        task.conn, child = self.context.Pipe(duplex=False)
        task.process = self.context.Process(
            target=_run, args=(child, self.initializer, self.initargs, task.fn, task.args), daemon=True
        )
        task.process.start()
        child.close()
        self.running.append(task)

    def sample(self) -> None:
        for task in self.running:
            task.memory = max(task.memory, process_memory(task.process.pid))
            if task.memory * MARGIN > self.estimate(task.key):
                self.estimates[task.key] = task.memory * MARGIN

    def finish(self, task: Task) -> Any:
        try:
            ok, value = task.conn.recv()
        except EOFError:
            ok, value = False, f"processus arrêté sans résultat (code {task.process.exitcode}), peut-être tué faute de mémoire"
        task.process.join()
        task.conn.close()
        self.running.remove(task)
        if task.memory > 0:
            peak = task.memory * MARGIN
            known = task.key in self.measured
            self.estimates[task.key] = max(self.estimate(task.key), peak) if known else peak
            self.measured.add(task.key)
        if not ok:
            raise RuntimeError(f"{task.key} a échoué :\n{value}")
        return value
