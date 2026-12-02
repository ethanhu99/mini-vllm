# MiniVLLM implementation roadmap

Build a single-GPU inference server that serves pretrained Qwen2.5-1.5B-Instruct, continuously batches independent requests, and manages the GPU memory used by their attention KV caches. The finished project includes a streaming API, reproducible measurements on the RTX 4080, and a GPU Docker demo. Use Python 3.11, PyTorch, Transformers, and FastAPI. Develop in WSL2 first and package the working server last.

The milestones follow the seven components in the two planning chats. Capture a baseline early and build a small Transformers-backed KV cache adapter in milestone 3 so the scheduler can advance generation one step at a time. Milestone 4 replaces that adapter's storage with engine-managed GPU blocks. [Original project idea](chatgpt-conversation://6b0a065d-caf8-83e8-b493-6f2aeaaadb68) · [Component-ordered follow-up plan](thread://01a22a3c-441a-7013-80cf-57873ac2216a?hostId=remote-wsl%3AUbuntu)

## Starting point

| Component | Current checkout at `ca70124` |
| --- | --- |
| Model | The CLI and `ModelRunner` load Qwen and generate text through Transformers. Runtime defaults come from `EngineConfig`. |
| API | `/generate`, `/generate/stream`, `/health`, and `/metrics` exist. The API lazily loads the model and exposes validation, timeouts, and request IDs. |
| Scheduler | A background worker collects compatible `/generate` requests for up to 10 ms by default, admits them through the scheduler, and runs one padded `generate()` call to completion. Compatibility currently requires matching token limits and temperatures. Streaming uses a separate path under the same model lock. |
| KV cache and sampling | Transformers handles these in the live generation path. `cache/` and `engine/sampling.py` contain standalone building blocks. |
| Benchmarks and packaging | The repository contains basic latency helpers, a metrics endpoint, and a starter Dockerfile. |

Start by capturing the current sequential and microbatched baselines, then implement manual single-request decoding in milestone 3. Keep the existing batch path available as a benchmark reference while the new worker matures.

For the original six-week cadence, use week 1 to reproduce the model and capture baselines, week 2 to verify the API, week 3 for continuous batching, week 4 for the block pool and sampler, week 5 for profiling, and week 6 for the benchmark report and GPU demo. Treat the completion checks as the milestones, especially if Qwen attention integration takes longer than a week.

## 1. Establish the environment and model baseline

1. On the Windows 10 host, use WSL2 with Ubuntu 22.04 and keep the checkout on the Linux filesystem. If setting up from scratch, run `wsl --install -d Ubuntu-22.04` in an elevated PowerShell and confirm the distribution shows version 2 in `wsl -l -v`. Install a WSL-compatible NVIDIA driver on Windows, then run `nvidia-smi` inside Ubuntu. Use the CUDA runtime supplied by PyTorch. Install a separate toolkit if later work needs to compile CUDA code. [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install) · [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)
2. Use a Python 3.11 installation with `venv` support. Select a Linux/Pip CUDA wheel compatible with the host driver. Save the exact wheel command, package versions, driver version, and model/tokenizer revision once the smoke test passes. [PyTorch installation selector](https://pytorch.org/get-started/locally/) · [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   # Run the CUDA wheel command from the PyTorch selector here.
   python -m pip install -e ".[dev]" httpx
   nvidia-smi
   python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))'
   python -m pytest -q
   python examples/run_inference.py "Explain KV caching briefly." --max-new-tokens 32
   python examples/run_inference.py "Explain KV caching briefly." --device cpu --dtype float32 --max-new-tokens 8
   ```

3. Preserve the single-request `ModelRunner.generate()` and padded microbatch paths. Collect a few fixed prompts with saved token IDs, greedy completions, and mixed prompt lengths. Use the same prompt formatting, model revision, special tokens, and stopping rules for later parity checks. Record cold load time separately from warmed generation. Save an initial sequential and concurrent API run before changing the worker.
4. Keep one source of runtime defaults, starting with `engine/config.py`. When adding benchmark modes and cache settings, make the API and CLI report the effective configuration. Wire in the example YAML only if it becomes part of the runtime contract.

**Done when** CPU and CUDA both generate text, the CUDA smoke test executes a GPU operation, and another run can reproduce the reference inputs and configuration.

## 2. Stabilize the inference API

1. Keep the routes and schemas in `api/`. Preserve the existing JSON response fields and SSE event sequence. Exercise `POST /generate` and `POST /generate/stream` with the same greedy prompt and compare the completed text. Keep `GET /health` for liveness and use a readiness indication tied to successful model load and worker startup.
2. Validate request fields at the API boundary. Tokenize once in the engine and enforce `prompt_tokens + max_tokens <= max_model_len` before admission. Carry one request ID through the route, scheduler, stream, logs, and metrics. Set a bounded queue, return a defined overload response such as HTTP 429, and document whether the timeout includes model load. Use one monotonic deadline for the stages covered by that contract.
3. Test invalid input, context-limit edges, queue overload, model failure, timeouts, disconnects, and simultaneous clients. Send an SSE error event if a stream fails after headers have been sent. Keep `examples/client.py` usable as a minimal end-to-end demo.

   ```bash
   python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
   ```

   ```bash
   curl -fsS http://127.0.0.1:8000/health
   curl -fsS http://127.0.0.1:8000/generate \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"Explain KV caching briefly.","max_tokens":32,"temperature":0}'
   curl -fsSN http://127.0.0.1:8000/generate/stream \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"Explain KV caching briefly.","max_tokens":32,"temperature":0}'
   ```

**Done when** API tests cover the public contract with a fake engine and both generation paths pass a real-model smoke test.

## 3. Implement continuous batching

### Build a runner that advances one step at a time

1. Extend `InferenceRequest` with tokenized input, generated token IDs, sampling options, deadline, finish reason, and the state needed to resume decoding. Track waiting, prefilling, decoding, and terminal outcomes. Give the engine worker ownership of mutable request and model state.
2. Add `prefill` and `decode_step` to `ModelRunner` using direct model forwards under inference mode. Prefill processes the prompt, populates the cache, and returns logits for the first generated token. Each decode step consumes the previous sampled token, appends its K/V, and returns logits for the next token. Use greedy selection first. Pin the Transformers version while implementing the chosen model's cache, position, and mask contract. [Transformers cache explanation](https://huggingface.co/docs/transformers/main/en/cache_explanation)
3. Start with independent per-request Transformers cache state. For a first batched decode implementation, pack histories into a padded batch, build attention masks and per-row positions for different history lengths, then unpack each result back to its request. Track this temporary packing cost in benchmarks. Verify single-request logits and generated IDs first, then mixed-length batches. Use a numerical tolerance for logits and investigate token differences near ties. Match the reference's EOS and generation configuration.

The single-request step runner was verified on the RTX 4080 with Transformers 5.24.1 and the pinned Qwen revision in the [baseline capture](../benchmarks/qwen-rtx4080-baseline.json). It reproduced all 128 greedy token IDs across the four prompts, including Qwen's configured repetition penalty.

`ModelRunner.decode_batch()` now runs one forward for mixed-length active requests. It left-pads their dense Transformers KV caches for the forward, masks the padding, and restores independent caches afterward. The RTX 4080 check matched all four baseline outputs plus a request that reached EOS while the others continued. [Packing measurements](../benchmarks/README.md#mixed-length-decode-profile)

### Share one worker between both API paths

```mermaid
flowchart LR
    API[JSON and streaming routes] --> Q[Bounded request queue]
    Q --> W[Scheduler and GPU worker]
    W --> M[Prefill and decode forwards]
    M <--> K[Per-request KV state]
    M --> S[Per-request token sampling]
    S -->|Advance active requests| W
    S -->|Publish tokens| API
```

1. Let async routes submit to the same bounded queue. Wake a single engine worker to manage FIFO admission and GPU calls. On each iteration, retire cancelled or finished requests, admit new work up to the sequence and token budgets, run bounded prefill work, advance the ready decode batch by one token, then publish results and release terminal state. Separate prefill and decode forwards are sufficient for the first implementation. Reserve decode progress under steady arrivals and cap prompt work per iteration so a burst of prompts cannot monopolize the worker.
2. Send token IDs and terminal events from the worker to request-specific consumers. Assemble the final text for `/generate` and forward incremental text for SSE. Use a bounded stream buffer with a defined slow-client policy so one client cannot stall GPU work. Handle split Unicode and flush pending text at completion. Record token timing before text buffering.
3. Check cancellation and deadlines before admission and between GPU steps. Let in-flight work reach a safe boundary, then release its cache and resolve its result once. Add explicit startup and shutdown handling so queued and active clients are settled and the worker can be joined.
4. Use a fake runner and synchronization events for the defining regression test. Fill both slots with A and B. Submit C after decoding begins. Finish B early, then prove C is admitted and produces a token while A is still decoding. Repeat with an SSE request sharing the same worker, different token limits, cancellation in both queue and decode, and a simulated runner failure. Verify each result stays attached to its request ID.
5. Select the step runner through an internal configuration setting during development. Switch the default API backend after the cache and sampling milestones pass, including parity for greedy requests and support for the existing positive-temperature requests.

Both routes use the shared worker with engine-managed GPU blocks by default. The slot-refill regression observes a late SSE request emitting text while a longer JSON request is still active. The `continuous` and `microbatch` overrides remain available for benchmark comparisons. [Shared worker tests](../tests/test_continuous_engine.py) · [Backend selection](../README.md#backend-selection)

**Done when** traces show mid-generation slot refill and a single shared worker serves both API modes. A real-GPU test with mixed lengths matches the greedy reference on the fixed fixtures.

## 4. Put the KV cache on an engine-managed block pool

1. Turn `cache/kv_cache.py` into the storage interface for the step runner. Budget physical K/V storage from the model config. Per-token bytes are approximately `2 × layers × KV heads × head dimension × dtype bytes`. Start with 16 tokens per block as an experimental default. Measure weights, runtime buffers, and temporary attention gathers separately, then size the pool with headroom for those allocations.
2. Preallocate K and V tensors indexed by layer, physical block, token offset, KV head, and head dimension. Extend `BlockManager` to reserve, append, and release blocks atomically. Use `BlockTable` to map a request's logical token block to a physical block. For position `p`, use table entry `p // block_size` and offset `p % block_size`. Bound capacity at admission. A simple first policy reserves enough blocks for the prompt and output budget, commits writes as tokens arrive, and returns the entire reservation at completion. Compare incremental allocation later if reservations materially reduce capacity.
3. Integrate the pool with the chosen Qwen attention path. Write new per-layer K/V to the request's blocks and use the block table to read its valid history during decode. For the first version, gather into a temporary dense view and call PyTorch attention. Validate masks, positions, grouped-query attention, and per-layer writes against the Transformers adapter. This implements paged storage with dense attention reads. An attention kernel that reads pages directly is a later optimization. [PagedAttention paper](https://arxiv.org/abs/2309.06180)
4. Test exhaustion, exact block boundaries, fragmented block IDs, failed prefill, and release on finish, error, or cancel. Ensure reuse cannot expose another request's stale values and occurs after prior GPU work is safe. Track live tokens, reserved and free blocks, and capacity stalls. Run churn tests until repeated arrivals and cancellations return pool occupancy to its starting level.

The opt-in `continuous-paged` backend reserves blocks for the prompt and maximum output at worker admission. If a reservation cannot fit yet, the FIFO head waits while active requests keep decoding. Qwen's cache hook writes each layer's K/V into the pool and gathers a temporary dense history per layer during decode. The worker releases reservations at retirement. [Pool implementation](../cache/kv_cache.py) · [Qwen cache adapter](../engine/qwen_cache.py) · [Worker lifecycle tests](../tests/test_continuous_engine.py)

On the RTX 4080 with Transformers 5.24.1, the paged runner reproduced all 128 saved greedy output tokens in single-request and mixed-length decode. Prefill and mixed-batch decode logits matched the dense adapter exactly on those fixtures. The shared worker reproduced the same tokens across JSON and SSE and returned all blocks when the requests completed. The next measurement is an end-to-end comparison with the dense continuous backend, including peak CUDA memory, latency, throughput, and cache occupancy. [Saved fixtures](../benchmarks/qwen-rtx4080-baseline.json)

The initial FP16 Qwen sizing target on the RTX 4080 is 448 MiB for 1,024 blocks. At 28 KiB per token, that covers eight full 2,048-token reservations. Isolated PyTorch CUDA allocator measurements showed 2.876 GiB for loaded weights and model buffers, 133 MiB of additional peak allocation during a warmed 2,048-token prefill with caching disabled, and 32 MiB of additional peak allocation to gather and stack eight full histories for one layer. A combined peak measurement with pool-backed attention is pending integration.

**Done when** prefill and decode use real GPU block storage, outputs match the reference on the fixed fixtures, and cache accounting survives repeated reuse and exhaustion.

## 5. Move sampling into the engine

1. Connect `engine/sampling.py` to each row of next-token logits. Keep greedy decoding for `temperature=0`. For positive temperatures, scale logits and sample per request. Add top-k and top-p as validated optional controls after temperature sampling works. Use request-local random generators for seedable tests and avoid coupling a request's random draws to its batch position.
2. Apply the configured EOS IDs and token budget immediately after sampling. Define how EOS is counted in output usage and keep it out of emitted text. Use one finish reason and one token accounting policy across JSON, SSE, and benchmarks.
3. Test greedy parity, fixed-seed sampling, filter boundaries, invalid inputs, and mixed sampling settings in one active batch. Verify clients that submit no new options retain the established defaults.

Step 1 is implemented on both continuous backends. JSON and SSE requests can override top-k and top-p and seed their own random generator. Temperature zero stays greedy, and omitted filters inherit the model's generation defaults. [Sampler](../engine/sampling.py) · [Request schema](../api/schemas.py)

Step 2 counts sampled EOS toward the output budget, omits it from text, and gives it precedence when it lands at the token limit. JSON, the SSE usage event, and the scaling benchmark report the same counts and finish reason. [API contract](../README.md#backend-selection) · [Benchmark capture](../benchmarks/capture_scaling_baseline.py)

Step 3 verified filter boundaries, invalid inputs on both routes, seeded sampling with fixed scores, and mixed sampling settings and output budgets in one active paged batch. Early EOS released the request's slot and KV blocks while a greedy peer kept decoding. On the RTX 4080, both continuous backends matched all saved greedy token IDs over JSON and SSE, and omitted sampling filters matched the model's explicit defaults. [Mixed-request regression](../tests/test_inference_engine.py)

**Done when** requests with different output budgets and sampling options can decode together, and early completion returns their slots and blocks.

## 6. Profile and optimize

1. Establish the FP16 reference. Sweep active sequence limits of 1, 2, 4, and 8, then try 16 if measured memory headroom permits. Vary prefill budget, prompt lengths, and KV block size independently. Use the profiler and worker timings to locate queueing, padding or packing, attention reads, transfers, and GPU idle time.
2. Compare the dense attention reference with a supported PyTorch SDPA backend or FlashAttention where the model and environment permit it. Verify what actually ran and repeat the parity tests. If dense KV gathering dominates enough to justify the work, prototype block-table-aware attention in Triton or CUDA against the same correctness fixtures. Keep custom kernels and C++ as extensions.
3. Evaluate INT8 and INT4 weight quantization on the same prompts where the chosen backend supports the pinned runtime and model. Measure peak memory, load time, generation speed, and output quality on fixed tasks. Keep FP16 available for comparisons and record any backend limitations encountered.

The first paged-decode profile in step 1 replayed eight FP16 Qwen requests on the RTX 4080. Caching the physical slot indices at reservation reduced CUDA stream synchronizations from 451 to 3 per batch step. Median decode time across seven timed rounds fell from 70.9 to 31.1 ms at 32 prompt tokens and from 85.4 to 34.9 ms at 1,792 prompt tokens. The trace showed PyTorch SDPA using its FlashAttention kernel for these equal-length batches. The next optimization is to batch the per-layer history gathers and verify mixed-length token parity. [Slot indexing](../cache/kv_cache.py)

Compared with the previous loopback capture, the optimized paged backend raised throughput from 68.1 to 162.5 tokens/s for eight 32-token prompts and from 59.2 to 98.3 tokens/s for eight 1,792-token prompts. At 12 requests/s, p95 time to first token fell from 7.80 to 2.14 seconds. All 276 timed requests matched the dense reference token IDs and returned all cache blocks at the end of each round.

Step 2 builds one right-aligned index tensor per paged decode batch and reuses it across all Qwen layers. On the RTX 4080, automatic SDPA used FlashAttention for equal-length batches and memory-efficient attention for mixed lengths. Both automatic and forced math SDPA preserved the 128 saved greedy tokens. The median for eight mixed-length requests fell from 38.86 to 27.80 ms per decode step, and the optimized trace attributed less than 1 ms per step to the gather on all three workloads. Direct block-table attention remains an extension. [Attention benchmark](../benchmarks/README.md#paged-decode-attention)

Step 3 evaluated TorchAO INT8 and packed INT4 weight-only quantization on the paged worker with BF16 activations and KV storage. Against BF16, peak memory for an eight-request mixed burst fell from 3.48 GiB to 2.26 GiB in INT8 and 1.86 GiB in INT4. Throughput fell from 139.4 to 95.9 and 57.2 output tokens/s respectively. INT8 matched the BF16 score on ten short-answer tasks, and INT4 missed two additional tasks. FP16 remains the serving default. Milestone 7 will compare the modes on a shared serving workload. [Quantization benchmark](../benchmarks/README.md#weight-only-quantization)

**Done when** at least one optimization has a controlled before-and-after result and the report explains which workload benefited and what changed in latency or memory.

## 7. Benchmark and monitor

1. Extend `benchmarks/benchmark.py`, `load_test.py`, and `results.py` into a runnable harness. Replay the same timestamped or seeded workload through direct Transformers, serialized API serving, the current microbatcher, continuous batching with the Transformers cache adapter, and continuous batching with the GPU block pool. Add supported quantized variants as separate comparisons. Use a common API protocol when comparing server modes and report direct runner timing separately.
2. Include a concurrency sweep and an arrival-rate test with a mix of short and long prompts and completions. Warm up each configuration, run repeat trials, and record model revision, software versions, hardware, dtype, actual token lengths, limits, arrival rate, and errors. Report cold starts separately.
3. Measure engine and client queue time consistently, end-to-end p50/p95 latency, TTFT, inter-token latency, output tokens/sec, completed requests/sec, GPU utilization where available, peak allocated and reserved CUDA memory, and KV occupancy. Measure engine TTFT from engine submission to the first sampled token. Measure client time to first visible text and label it separately because SSE may buffer text across tokens. Calculate output throughput from generated tokens divided by the wall time for the entire measured run.
4. Extend `/metrics` and the existing dashboard helper with queue depth, active requests, failures, cancellations, and cache occupancy. Export per-request records and summary tables locally. Publish aggregate charts for throughput, p95 TTFT, and peak memory by concurrency. Include one request timeline demonstrating mid-generation admission. A Python plotting script is enough for the report. Prometheus and Grafana can extend the live demo.

Step 1 provides a single command for the shared JSON serving comparison, including paged FP16, BF16, INT8, and INT4. The report embeds the workload for replay and reports direct Transformers timings separately. [Shared serving comparison](../benchmarks/README.md#shared-serving-comparison)

Step 2 adds mixed workloads at client concurrency 1, 2, 4, and 8 and at arrival rates of 4 and 12 requests per second. The report saves the scenarios and run settings for replay and records how closely the client met the scheduled arrival rate. [Concurrency and sustained arrivals](../benchmarks/README.md#concurrency-and-sustained-arrivals)

Step 3 records engine and client queue time, engine TTFT, inter-token latency, and paged KV occupancy in the shared harness. Continuous modes can replay the same workloads over SSE to measure client time to first visible text. The reports also include device-wide GPU utilization samples where available. [Queue, token timing, and GPU activity](../benchmarks/README.md#queue-token-timing-and-gpu-activity)

Step 4 adds live queue, active request, cancellation, and paged KV metrics. The terminal dashboard can poll the endpoint. The report command exports CSV tables and generates the concurrency charts and a timeline from a measured overlapping request pair. [Live dashboard](../README.md#live-metrics) · [Benchmark report](../benchmarks/README.md#benchmark-report)

**Done when** a documented command can reproduce the comparison, failures are visible alongside successes, and charts can be traced to the workload and configuration that generated them.

## 8. Package, verify, and publish

1. Update the starter `Dockerfile` to explicitly install the tested CUDA-enabled Torch build and pin the working dependencies. The existing image installs the project without explicitly installing Torch. Use a base image with a compatible Python and runtime, a single Uvicorn worker for the GPU, and a mounted Hugging Face cache for model files. Verify host support for Docker Desktop and its WSL2 GPU backend before selecting the packaging host. [Docker Desktop Windows requirements](https://docs.docker.com/desktop/setup/install/windows-install/) · [Docker Desktop GPU passthrough](https://docs.docker.com/desktop/features/gpu/)
2. After updating the image, verify that PyTorch sees the GPU inside the container before running the same JSON, SSE, timeout, and concurrency smoke tests. Stop the native API before starting the container so each benchmark has the GPU to itself.

   ```bash
   docker build -t mini-vllm:local .
   docker run --rm --gpus all --entrypoint python3.11 mini-vllm:local \
     -c 'import torch; print(torch.cuda.get_device_name(0))'
   docker run --rm --gpus all -p 127.0.0.1:8000:8000 \
     -e HF_HOME=/hf-cache -v mini-vllm-hf-cache:/hf-cache mini-vllm:local
   ```

3. Compare native WSL and Docker under the same warmed workload. Document both setups, the request flow from HTTP through scheduler and cache to sampler, reproduction commands, measured tradeoffs, and the current single-GPU and model scope. Keep weights and raw benchmark data local. Publish compact benchmark summaries, a demo script, and regression tests with the repository.
4. Use actual results in the portfolio write-up. For example, describe the continuous admission and GPU cache design, then give measured output tokens/sec and p95 TTFT relative to the named baseline at a stated concurrency.

**Release checklist**

- [ ] Clean setup can run the CPU tests and Qwen GPU smoke test.
- [ ] Greedy parity and mixed-length output isolation pass on the fixed fixtures.
- [ ] A late request starts generating before an earlier long request finishes, including when streaming and non-streaming clients overlap.
- [ ] Cancellation, failures, and slow clients leave the worker and cache usable for the next request.
- [ ] The GPU container passes the same API smoke tests as native WSL.
- [ ] The README, architecture notes, demo, and benchmark report support the published claims.
