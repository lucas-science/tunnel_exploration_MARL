import pytest

from src.utils.process_pool import ProcessPool


def allocate(megabytes: int) -> int:
    block = bytearray(megabytes * 2**20)
    for i in range(0, len(block), 4096):
        block[i] = 1
    import time

    time.sleep(1)
    return megabytes


def fail() -> None:
    raise ValueError("boom")


def test_results_and_learned_memory():
    with ProcessPool(workers=2, memory_fraction=0.5) as pool:
        for size in (100, 120, 140):
            pool.submit(allocate, size)
        results = sorted(result for _, result in pool.results())
    assert results == [100, 120, 140]
    assert pool.estimates["allocate"] >= 140 * 2**20


def test_failure_is_raised():
    with ProcessPool(workers=1, memory_fraction=0.5) as pool:
        pool.submit(fail)
        with pytest.raises(RuntimeError, match="boom"):
            list(pool.results())
