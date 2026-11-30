"""Cost models. Everything here is an *estimate* unless fed measured bills."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ApiPrice:
    """List prices in USD per million tokens. Supply current prices; none are built in."""

    input_per_mtok: float
    output_per_mtok: float


def estimated_api_cost(input_tokens: int, output_tokens: int, price: ApiPrice) -> float:
    """Token-billing estimate. Not a measured bill: provider-side tokenization, caching
    discounts, minimum charges and hidden reasoning tokens can make real invoices differ."""
    return (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1e6


def local_cost_per_task(
    gpu_seconds_per_task: float,
    gpu_hourly_usd: float,
    adaptation_gpu_hours: float = 0.0,
    amortization_tasks: int | None = None,
) -> float:
    """Serving cost per task plus one-off adaptation cost spread over a task volume."""
    serving = gpu_seconds_per_task / 3600 * gpu_hourly_usd
    if adaptation_gpu_hours and not amortization_tasks:
        raise ValueError("amortization_tasks is required when adaptation cost is included")
    adaptation = (
        adaptation_gpu_hours * gpu_hourly_usd / amortization_tasks if amortization_tasks else 0
    )
    return serving + adaptation


def break_even_tasks(
    adaptation_gpu_hours: float, baseline_gpu_seconds: float, adapted_gpu_seconds: float
) -> float | None:
    """Tasks needed before adaptation compute is repaid by per-task savings; None if never."""
    saving = baseline_gpu_seconds - adapted_gpu_seconds
    if saving <= 0:
        return None
    return adaptation_gpu_hours * 3600 / saving


def quality_adjusted_cost(cost_per_task: float, task_success_rate: float) -> float:
    """Cost per *successfully completed* task."""
    if not 0 < task_success_rate <= 1:
        raise ValueError("task_success_rate must be in (0, 1]")
    return cost_per_task / task_success_rate
