# Inference cost: measured prefill and decode latency

**Kind:** exploratory (dev split). **Configs:** `configs/inference_cost/qwen05b_prefill_k1_dev_v2.yaml`
(single sentences), `configs/inference_cost/qwen05b_prefill_k32_dev_v2.yaml` (32 sentences per
prompt).

**Hypothesis.** For meaning-equivalent prompts, prefill latency on a local GPU grows with the
prompt's token count, so the Arabic/English token premium appears as a prefill-latency
premium. Falsified if the 95% CI of the paired prefill-time ratio includes 1 while the token
ratio does not.

**Baseline.** The parallel English prompt, same model, same session, interleaved order.

**Reproduce.** Requires the `inference` extra and a CUDA GPU (about 1 GB of weights are
downloaded to the Hugging Face cache).

```bash
uv pip install -e ".[inference]"
ate bench-inference --config configs/inference_cost/qwen05b_prefill_k1_dev_v2.yaml
ate bench-inference --config configs/inference_cost/qwen05b_prefill_k32_dev_v2.yaml
```

**Outputs** (`reports/inference_cost/<run>/`): `per_prompt.csv`, `summary.csv`, `run.json`
(includes wall time, GPU-hours, peak memory and NVML energy when available).

**Failure conditions.** Timing noise larger than the effect (check the interval width);
another process using the GPU; thermal throttling across a long run.

**Limitations.** Batch size 1, one 0.5B model, eager PyTorch, WSL2 desktop GPU. Decode length
is forced equal, so output-side token cost is not measured. Raw prompts without a chat
template. No quality measurement, so this is cost, not quality-adjusted cost. Results do not
transfer automatically to batched serving engines.
