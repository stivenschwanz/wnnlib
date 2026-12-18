import numpy as np
import pytest

from wnnlib.vgram.VGRAMCountMemory import VGRAMCountMemory


def test_shared_recall_and_discount():
    memory = VGRAMCountMemory(3, 4, capacity=2, distance=1, forgetting_factor=0.5)
    key = np.array([True, False, False])
    neighbor = np.array([True, True, False])
    counts, total = memory.recall(key)
    assert total == 0 and not counts.any()
    memory.update(key, [0, 1], weight=2)
    memory.update(neighbor, [0, 3])
    assert memory.size == 1
    counts, total = memory.recall(key)
    np.testing.assert_array_equal(counts, [2, 1, 0, 1])
    assert total == 2
    counts[:] = 0
    np.testing.assert_array_equal(memory.recall(neighbor)[0], [2, 1, 0, 1])


def test_evict_entire_least_used_context_only_on_miss():
    memory = VGRAMCountMemory(3, 3, capacity=2, distance=0)
    a, b, c = np.eye(3, dtype=bool)
    memory.update(a, [0])
    memory.update(b, [0, 1], weight=5)
    memory.update(a, [2])
    memory.update(c, [2])
    assert memory.size == 2
    assert memory.recall(b)[1] == 0
    assert memory.recall(a)[1] == 2
    counts, total = memory.recall(c)
    np.testing.assert_array_equal(counts, [0, 0, 1])
    assert total == 1
    used, capacity, fraction = memory.memory_stats()
    assert used == capacity and fraction == 1


@pytest.mark.parametrize("bits", [[0, 0], [0, 3], [-1], [1.5], [2, 1]])
def test_invalid_update_does_not_evict(bits):
    memory = VGRAMCountMemory(1, 3, capacity=1, distance=0)
    memory.update([True], [1])
    with pytest.raises(ValueError):
        memory.update([False], bits)
    assert memory.recall([True])[1] == 1
