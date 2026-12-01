# Benchmarks

Store benchmark scripts here. Report model, hardware, dtype, prompt/output lengths, concurrency, warmup policy, and measurements with every result. Keep generated result files out of version control unless they are summarized in documentation.

## Direct Transformers baseline

Ran Qwen2.5-1.5B-Instruct in FP16 on the RTX 4080 by calling Transformers `model.generate()` directly. The workload reuses the four HTTP baseline prompts, pinned model and tokenizer revision, greedy settings, and 32-token cap. It runs the prompts sequentially, with two warmup rounds and seven measured rounds. Timing includes tokenization, transfer to the GPU, generation, and text decoding. Model load is recorded separately.

| Median time for all four prompts | Median per-request latency | Median output throughput |
| ---: | ---: | ---: |
| 1,811.1 ms | 446.8 ms | 70.7 tokens/s |

Every timed round matched the saved input IDs, all 128 greedy output token IDs, and the decoded text. The [direct capture](qwen-rtx4080-transformers-baseline.json) includes all timing samples and runtime details. The direct and HTTP timings come from separate runs. To rerun with the pinned model already cached, run this from the repository root.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_transformers_baseline benchmarks/results/qwen-transformers-rerun.json
```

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

## Mixed-length decode baseline

Captured on the RTX 4080 before integrating the shared API worker. The runner replays the saved greedy token IDs from the four HTTP fixtures, starting with prompt lengths of 6, 21, 26, and 93 tokens. Each round advances all four requests by 31 positions, with two warmup rounds and seven measured rounds per mode. The timed region includes cache updates and Python dispatch. Prefill, token selection, HTTP, and queueing are outside the timed region.

| Mode | Median round time | Decode positions per second |
| --- | ---: | ---: |
| Four independent decode calls per step | 1,544.1 ms | 80.30 |
| One mixed-length batch per step | 718.0 ms | 172.71 |

The [decode capture](qwen-rtx4080-decode-baseline.json) includes all timing samples, runtime versions, and fingerprints of the runner and fixture. To rerun with the pinned Qwen revision cached locally, run this from the repository root.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_decode_baseline benchmarks/results/qwen-decode-rerun.json
```

## Mixed-length decode profile

`ModelRunner.decode_batch()` labels cache work with `decode_batch.pack_kv` and `decode_batch.unpack_kv`. On the same RTX 4080 and Qwen revision, an eight-step PyTorch CPU and CUDA profiler trace used four requests starting at the baseline prompt lengths of 6, 21, 26, and 93 tokens. The profiler attributed about **0.64 ms of CUDA kernel time to packing** and **0.83 ms to unpacking** per batch step, averaged over the trace. These ranges measure the temporary dense-cache conversion within the runner. The HTTP baseline above measures end-to-end request latency.
