"""Vector-valued VGRAM memory for binary observations."""

import numpy as np


class VGRAMCountMemory:
    """Associate a binary context with activation counts and a shared total.

    A single nearest-neighbor search selects the entire record. A context
    within the Hamming distance threshold uses the existing record. A miss
    during learning creates a record or replaces the least frequently
    accessed one. Ties use the first row. All statistics of a replaced
    record are discarded together.

    The forgetting factor discounts evidence on each update to that
    particular record. The caller supplies the prior separately.
    """

    def __init__(self, pattern_length, output_width, capacity, distance, forgetting_factor=1.0):
        if min(pattern_length, output_width, capacity) <= 0:
            raise ValueError("Pattern length, output width and capacity must be positive.")
        if not 0 <= distance <= pattern_length:
            raise ValueError("Distance must be between zero and the context width.")
        if not 0 < forgetting_factor <= 1:
            raise ValueError("Forgetting factor must be in (0, 1].")

        self.distance = distance
        self.forgetting_factor = forgetting_factor
        self.patterns = np.empty((capacity, pattern_length), dtype=bool)
        self.counts = np.zeros((capacity, output_width))
        self.totals = np.zeros(capacity)
        self.frequencies = np.zeros(capacity, dtype=np.int64)
        self.size = 0

    def _match(self, pattern):
        if pattern.shape != self.patterns.shape[1:] or pattern.dtype != np.bool_:
            raise ValueError("Expected a Boolean context of the configured width.")
        if not self.size:
            return None
        distances = np.count_nonzero(self.patterns[:self.size] != pattern, axis=1)
        index = distances.argmin()
        return index if distances[index] <= self.distance else None

    def recall(self, pattern):
        """Return a snapshot of (counts, total), or zero evidence on a miss."""
        index = self._match(np.asarray(pattern))
        if index is None:
            return np.zeros(self.counts.shape[1]), 0.0
        self.frequencies[index] += 1
        return self.counts[index].copy(), self.totals[index]

    def update(self, pattern, active_bits, weight=1.0):
        """Add one observation given its sorted, distinct active coordinates."""
        pattern = np.asarray(pattern)
        bits = np.asarray(active_bits)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Observation weight must be finite and positive.")
        if bits.ndim != 1 or (bits.size and (
            bits.dtype.kind not in "iu" or bits[0] < 0 or bits[-1] >= self.counts.shape[1]
            or np.any(bits[1:] <= bits[:-1])
        )):
            raise ValueError("Expected sorted, unique active indices within the output width.")

        index = self._match(pattern)
        if index is None:
            if self.size == len(self.patterns):
                index = self.frequencies.argmin()
                self.counts[index].fill(0)
                self.totals[index] = 0
                self.frequencies[index] = 0
            else:
                index = self.size
                self.size += 1
            self.patterns[index] = pattern
        elif self.forgetting_factor != 1:
            self.counts[index] *= self.forgetting_factor
            self.totals[index] *= self.forgetting_factor

        if bits.size:
            self.counts[index, bits] += weight
        self.totals[index] += weight
        self.frequencies[index] += 1

    def memory_stats(self):
        """Return used KiB, allocated KiB and the fraction of occupied rows."""
        arrays = (self.patterns, self.counts, self.totals, self.frequencies)
        capacity = sum(a.nbytes for a in arrays) / 1024
        fraction = self.size / len(self.patterns)
        return capacity * fraction, capacity, fraction
