"""GPU power sampling via NVML, integrated to energy. Optional: returns None if unavailable."""

from __future__ import annotations

import threading
import time


class PowerSampler:
    """Samples board power in a background thread and integrates it (trapezoid rule).

    NVML reports whole-board power at a coarse refresh rate, so energies for
    intervals shorter than a few hundred milliseconds are unreliable. Use it for
    whole-workload totals, not per-request numbers.
    """

    def __init__(self, interval_s: float = 0.05, device_index: int = 0):
        self.interval_s = interval_s
        self.device_index = device_index
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self.available = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            pynvml.nvmlDeviceGetPowerUsage(self._handle)
            self.available = True
        except Exception:  # noqa: BLE001 - any NVML failure means "not measurable here"
            self.available = False

    def _run(self) -> None:
        while not self._stop.is_set():
            watts = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            self.samples.append((time.perf_counter(), watts))
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PowerSampler:
        if self.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()

    @property
    def joules(self) -> float | None:
        return integrate(self.samples) if self.available and len(self.samples) > 1 else None

    @property
    def mean_watts(self) -> float | None:
        if not self.available or not self.samples:
            return None
        return sum(w for _, w in self.samples) / len(self.samples)


def integrate(samples: list[tuple[float, float]]) -> float:
    return sum(
        (t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(samples, samples[1:], strict=False)
    )
