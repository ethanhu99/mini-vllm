# Benchmarks

Store benchmark scripts here. Report model, hardware, dtype, prompt/output lengths, concurrency, warmup policy, and measurements with every result. Keep generated result files out of version control unless they are summarized in documentation.

## Qwen RTX 4080 baseline

Captured on November 30, 2026, at `ca70124` using Qwen2.5-1.5B-Instruct in float16 on an RTX 4080 under WSL2. The workload sends the same four raw-text prompts (6, 21, 26, and 93 input tokens) over loopback HTTP to `POST /generate`, with a 32-token limit and greedy decoding. Each mode used two warmup rounds and seven measured rounds, alternating which mode went first. The sequential client waited for each response before sending the next request. In concurrent mode the client submitted all four requests together, and each round formed one padded microbatch using the default 10 ms batching window.

| Mode | Median time for all four requests | Median per-request API latency | Median output throughput |
| --- | ---: | ---: | ---: |
| Sequential | 1,884.0 ms | 477.6 ms | 67.9 tokens/s |
| One microbatch of four | 597.4 ms | 594.3 ms | 214.3 tokens/s |

All four prompts generated 32 tokens with identical IDs between modes. The local cached model and tokenizer loaded in 6.06 s before warmup. Workload time includes the loopback client and HTTP overhead. Per-request latency comes from the API response and includes the batching wait. Output throughput counts the generated tokens across all four requests over the client-observed workload time.

The [reference capture](qwen-rtx4080-baseline.json) contains the raw prompts, input and output token IDs, completions, individual timing samples, package versions, and the pinned model and tokenizer revision. To repeat the run from the repository root with that revision already in the Hugging Face cache, use the CUDA-enabled project environment and write the new run under `results/`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_baseline benchmarks/results/qwen-rerun.json
```
