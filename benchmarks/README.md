# Benchmarks

Greedy fixture capture and the scaling warmups validate model scores before recording timing samples. SSE readers accept successful streams with no visible text and omit those requests from first-text latency calculations. The latency summaries use inclusive interpolation for p95.

Store benchmark scripts here. Report model, hardware, dtype, prompt/output lengths, concurrency, warmup policy, and measurements with every result. Keep generated result files out of version control unless they are summarized in documentation.

## Shared serving comparison

Run from the repository root with the pinned Qwen2.5-1.5B-Instruct snapshot already cached. The default workload sends all four saved greedy prompts in one burst, with a 32-token cap per request. By default, each mode gets two warmups and three measured trials. For INT8 and INT4, make the optional TorchAO 0.18.0 dependency available using the [weight-only quantization setup](#weight-only-quantization). The CLI records these modes as skipped when TorchAO is absent.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-shared-serving.json --rounds 7
```

The report embeds the workload and can be used as input to a new run. A standalone workload JSON uses a top-level `requests` array. Each row has a unique `request_id`, a `prompt`, an `offset_seconds` relative to trial start, a `max_tokens` cap, and an optional `temperature` of 0. List requests in order of scheduled arrival. Reuse a common cap for requests intended to form a fixed microbatch.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-shared-serving-replay.json \
  --workload benchmarks/results/qwen-shared-serving.json
```

All serving modes use the same loopback `POST /generate` route. The serialized reference accepts the same arrivals with one active sequence and a zero batch wait. Trials include client-observed wall time and per-request latency, actual launch offsets, API request IDs, usage, and failures. They also record PyTorch CUDA allocator peaks and any fixed batch sizes. Output throughput uses completed requests' generated token counts divided by the wall time of the whole trial. The direct Transformers section processes the same requests serially in process, with no arrival pacing. Startup is recorded separately. Paged INT8 and INT4 use BF16 activations and KV storage, with a paged BF16 control.

For a shorter run, pass `--rounds 1 --warmups 1`. Use `--modes` followed by one or more names from `--help` to select specific modes. The CLI writes the results and returns a nonzero exit status for a failed mode or an explicitly selected mode that was skipped.

## Concurrency and sustained arrivals

Run the Step 2 suite from the repository root with the same cached Qwen snapshot. With TorchAO available, the suite compares all seven HTTP serving modes. Each backend starts once, and the report stores startup separately. The defaults are one warmup and three measured trials per case and backend.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-load-suite.json --suite load
```

The concurrency sweep uses 1, 2, 4, and 8 client workers. Each case runs the same eight requests, crossing prompt lengths of 32, 256, 1,024, and 1,792 tokens with 12- and 32-token output caps. All requests are available at trial start, and each client takes the next request once its previous request finishes. The sustained cases replay the same mix on schedules of 4 and 12 requests per second, with 48 requests per trial. The client sends these requests at their scheduled offsets independently of prior completions, subject to the client worker limit.

The report includes the configured arrival rate, achieved client launch rate, launch-delay percentiles, completed requests per second, and failures. Launch rate spans the first to last client launch. Completion and token rates use the full trial wall time, including the time it takes to finish queued work.

Use a saved report as the `--workload` input to replay its scenarios and saved run settings. The report records protocol, modes, model revision, engine configuration, warmups, and trial count. Use `--cases`, `--modes`, `--warmups`, or `--rounds` to override the corresponding setting. The original Step 1 workload files and reports can still supply the request list.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-load-replay.json --workload benchmarks/results/qwen-load-suite.json \
  --cases concurrency-8 arrivals-12 --modes continuous-paged
```

### Fixed microbatching and paged continuous batching

The mixed JSON `arrivals-12` case ran FP16 Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` on one RTX 4080 in WSL. Each backend ran one warmup and three measured trials of 48 requests. Each client replay reached the offered rate of 12 requests/s, and each backend completed all 144 timed requests. The backends had an eight-sequence limit. Fixed microbatching used a 10 ms batch collection window.

| Serving backend | Median output tokens/s | p95 engine TTFT (s) | p95 inter-token time (ms) |
| --- | ---: | ---: | ---: |
| Fixed microbatching (`microbatch`) | 149.6 | 2.62 | 23 |
| Dense continuous batching (`continuous`) | 148.3 | 2.15 | 109 |
| Paged continuous batching (`continuous-paged`) | 189.1 | 0.96 | 104 |

Replay the case from the repository root with the pinned snapshot cached locally.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-arrivals-12.json --suite load --cases arrivals-12 \
  --protocol json --modes microbatch continuous continuous-paged --warmups 1 --rounds 3
```

## Queue, token timing, and GPU activity

Shared benchmark reports include per-request timestamps relative to trial start and p50/p95 summaries in seconds. Client queue time runs from submission to the client executor to HTTP launch. Scheduled-to-launch delay also includes any delay before executor submission. Engine queue time runs from engine submission to prefill start and includes prompt preparation. Engine TTFT runs from engine submission to the first sampled token. Inter-token latency measures the time between consecutive sampled tokens, including a sampled EOS. For direct Transformers, first-token timing starts at the in-process request call and the client and engine queue summaries are empty.

JSON replay measures engine timing for every serving mode, including fixed microbatching. Transformers generation records CUDA events after each token selection and reads them when generation completes. Fixed-batch rows share the step timestamps up to their own completion. Continuous batching records token timestamps on the worker. To measure client time to first visible text, run a separate SSE replay with continuous modes.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-token-timing-sse.json --workload benchmarks/results/qwen-load-suite.json \
  --protocol sse --cases concurrency-8 arrivals-4 arrivals-12 --modes continuous continuous-paged
```

First-text timing runs from the HTTP launch to the first nonempty SSE text event. A completed stream with no visible text keeps a null first-text value and still contributes to engine timing and throughput. SSE replays use continuous modes because legacy streaming bypasses fixed microbatch admission.

Each timed trial records peak allocated and reserved CUDA memory. Where available, the harness samples device-wide GPU activity with `nvidia-smi` every 200 ms and reports the sample count, mean, p95, and peak. Short trials can contain zero samples. Unavailable telemetry is recorded with a reason and null summary values. Paged modes also report peak committed tokens, peak reserved blocks, minimum free blocks, capacity stalls, and free blocks at trial end.

## Benchmark report

Replay the saved load suite with the four concurrency cases to produce one instrumented JSON capture for the charts. Set up the cached model and optional TorchAO as above. The saved report supplies the original modes, warmups, and trial count.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m benchmarks.benchmark \
  benchmarks/results/qwen-concurrency-instrumented.json \
  --workload benchmarks/results/qwen-load-suite.json \
  --cases concurrency-1 concurrency-2 concurrency-4 concurrency-8
```

Use a Python environment with Matplotlib to render the report. Generate or reuse the SSE capture from [Queue, token timing, and GPU activity](#queue-token-timing-and-gpu-activity) for the timeline.

```bash
python3 -m benchmarks.report benchmarks/results/qwen-concurrency-instrumented.json \
  benchmarks/results/qwen-report --timeline benchmarks/results/qwen-token-timing-sse.json
```

Open `report.md` in the output directory for the throughput, p95 engine TTFT, peak allocated and reserved CUDA memory charts, and a two-request timeline from a measured trial. `summary.csv` includes backend and case failures. `requests.csv` includes measured requests and failed warmups. `manifest.json` records both source checksums, run settings, and the request IDs used in the timeline.

## Native WSL and Docker

Build `mini-vllm:local` using the [GPU Docker instructions](../README.md#gpu-docker-image) and cache the pinned Qwen snapshot before switching to offline mode. The comparison uses `continuous-paged` in FP16 on one GPU. Stop any running MiniVLLM server and run the commands in order from the repository root.

The benchmark harness starts its own instrumented loopback HTTP server in each environment. Docker uses the installed serving package and mounts the benchmark sources, offline Hub cache, and output directory. To try the packaged API, start the normal server and run the [HTTP demo](../examples/client.py) with `python examples/client.py`. [Request lifecycle](../docs/architecture.md#default-request-lifecycle)

```bash
mkdir -p "$PWD/benchmarks/results"
reports=$(mktemp -d "$PWD/benchmarks/results/m8-deployment.XXXXXX")
hf_hub_cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_native() {
  local output=$1
  shift
  .venv/bin/python -m benchmarks.benchmark "$reports/$output" "$@"
}

run_docker() {
  local output=$1
  shift
  docker run --rm --gpus all --network none \
    --mount "type=bind,src=${hf_hub_cache},dst=/hf-hub,readonly" \
    --mount "type=bind,src=$PWD/benchmarks,dst=/benchmark-src/benchmarks,readonly" \
    --mount "type=bind,src=${reports},dst=/reports" \
    -e HF_HUB_CACHE=/hf-hub -e HF_HUB_OFFLINE -e OMP_NUM_THREADS -e MKL_NUM_THREADS \
    -w /benchmark-src mini-vllm:local \
    python -m benchmarks.benchmark "/reports/$output" "$@"
}

run_native native-burst.json --modes continuous-paged --protocol json --warmups 2 --rounds 7
run_docker docker-burst.json --modes continuous-paged --protocol json --warmups 2 --rounds 7
run_native native-load.json --suite load --modes continuous-paged --protocol json --warmups 1 --rounds 3
run_docker docker-load.json --workload /reports/native-load.json
run_docker docker-sse.json --workload /reports/native-load.json --protocol sse \
  --cases concurrency-8 arrivals-4 arrivals-12
run_native native-sse.json --workload "$reports/docker-sse.json"
```

The RTX 4080 comparison used driver `621.40`, Python `3.11.18`, PyTorch `2.15.0+cu132`, and Transformers `5.24.1` in both environments. The JSON burst used two warmups and seven measured trials. Each mixed-workload case used one warmup and three measured trials. The JSON runs started on WSL and the SSE runs started in Docker. Each pair matched the model revision, request schedule, engine settings, and attention backend (`sdpa`). Some indirect packages differed, including `huggingface-hub` and `nvidia-nvjitlink`, so these measurements compare the tested deployments.

The values in each cell are **native WSL / Docker**. Throughput is the median across trials. Both p95 columns summarize the completed requests across measured trials.

| Workload | Output tokens/s | p95 engine TTFT (ms) | p95 first visible text (ms) |
| --- | ---: | ---: | ---: |
| JSON, four-request burst | 164.3 / 176.8 | 104 / 98 | — |
| JSON, concurrency 1 | 61.7 / 59.1 | 75 / 77 | — |
| JSON, concurrency 2 | 88.5 / 89.3 | 92 / 91 | — |
| JSON, concurrency 4 | 143.5 / 140.4 | 182 / 185 | — |
| JSON, concurrency 8 | 163.7 / 164.8 | 416 / 415 | — |
| JSON, 4 requests/s | 85.0 / 85.0 | 87 / 90 | — |
| JSON, 12 requests/s | 191.6 / 195.2 | 838 / 800 | — |
| SSE, concurrency 8 | 148.0 / 154.0 | 435 / 413 | 442 / 420 |
| SSE, 4 requests/s | 84.8 / 85.0 | 87 / 92 | 88 / 93 |
| SSE, 12 requests/s | 186.0 / 183.0 | 1,014 / 1,089 | 1,016 / 1,091 |

Mixed-workload throughput medians were within 5% in every case. Both deployments reached 3.42 GiB peak allocated GPU memory and 3.68 GiB peak reserved. The harness reached both scheduled arrival rates and recorded zero failures across 724 measured requests per environment and their warmups. All 1,024 KV blocks were free at the end of every timed trial, with zero cache capacity stalls.

All 28 timed burst responses per environment matched the saved fixtures. In the mixed load, one native JSON response at 4 requests/s used different wording for a 1,792-token prompt. It had the same token counts and finish reason as its Docker counterpart. The other 17 native repetitions of that prompt and output cap in that case matched Docker.

## GPU memory measurements

Each capture script now records starting and peak **allocated** memory (live PyTorch CUDA allocations) and **reserved** memory (GPU memory held by PyTorch's caching allocator) in bytes for every timed round. The summary reports the maximum peak across the timed rounds and the largest increase in allocated memory above that round's start. The scripts synchronize CUDA and reset the peak counters outside the latency timers.

The model is already loaded when memory sampling starts. The full-generation and HTTP rounds include prefill and decode. The decode-only rounds start after prefill and already hold their prompt caches. Reserved memory reflects the warmed allocator and can carry over from earlier rounds. These are process-local PyTorch measurements. CUDA context memory, allocations outside the PyTorch allocator, and other processes fall outside their scope.

The RTX 4080 rerun recorded the following maxima across seven timed rounds per case. [Raw memory samples](qwen-rtx4080-memory.json)

| Capture | Workload | Peak allocated (GiB) | Peak reserved (GiB) | Largest increase above starting allocation (MiB) |
| --- | --- | ---: | ---: | ---: |
| Direct Transformers | Sequential | 2.891 | 3.086 | 15.31 |
| Original HTTP baseline | Sequential | 2.891 | 3.105 | 15.31 |
| Original HTTP baseline | Fixed microbatch | 2.914 | 3.105 | 38.24 |
| Paired HTTP comparison | Fixed, simultaneous | 2.914 | 3.135 | 38.24 |
| Paired HTTP comparison | Continuous, simultaneous | 2.921 | 3.135 | 45.99 |
| Paired HTTP comparison | Fixed, staggered | 2.891 | 3.135 | 15.31 |
| Paired HTTP comparison | Continuous, staggered | 2.904 | 3.135 | 28.72 |
| Decode only | Independent steps | 2.892 | 3.113 | 11.81 |
| Decode only | Batched steps | 2.922 | 3.113 | 42.82 |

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

## Continuous batching over HTTP

The fixed and continuous backends share one warmed FP16 Qwen instance on the RTX 4080 and alternate run order. Each backend gets two warmup rounds and seven timed rounds. The simultaneous workload sends the four baseline prompts together with a 32-token limit. The staggered workload sends a JSON request with a 64-token limit, then starts a 32-token SSE request about 150 ms later. Latency to first text starts when the SSE client begins its request and ends at the first nonempty text fragment received over loopback HTTP.

| Workload and metric | Fixed microbatch | Continuous batching |
| --- | ---: | ---: |
| Simultaneous, median time for all four requests | 538.2 ms | 794.8 ms |
| Simultaneous, median per-request API latency | 535.0 ms | 773.7 ms |
| Simultaneous, median output throughput | 237.8 tokens/s | 161.0 tokens/s |
| Staggered, median time to first SSE text | 779.8 ms | 21.6 ms |
| Staggered, median long JSON request latency | 914.8 ms | 1,065.6 ms |
| Staggered, SSE text arrived before long JSON completed | 0 of 7 | 7 of 7 |

Both backends reached a batch size of four in every simultaneous round. All JSON and SSE completions matched the corresponding greedy reference text in both workloads. The continuous backend used the dense Transformers cache adapter for this run.

The [raw capture](qwen-rtx4080-continuous-baseline.json) contains per-round timings, batch sizes, and arrival offsets. To rerun with the pinned Qwen revision cached locally, run this from the repository root.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_continuous_baseline benchmarks/results/qwen-continuous-rerun.json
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

## Paged decode attention

The RTX 4080 capture used the pinned FP16 Qwen revision, PyTorch 2.15.0+cu132, and Transformers 5.24.1. Each case ran eight requests with identical prompt IDs and a fixed 15-step token replay across modes. The table reports median milliseconds per batch step over seven warmed rounds. Timing excludes prefill and sampling. A separate profiler run records the dispatched SDPA operators.

| Prompt lengths | Dense math SDPA | Dense automatic SDPA | Paged automatic SDPA before | Paged automatic SDPA after | Paged math SDPA after | Automatic SDPA dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32 × 8 | 32.38 | 25.69 | 30.06 | 20.79 | 25.93 | FlashAttention |
| 1,792 × 8 | 54.51 | 32.89 | 40.18 | 27.56 | 46.68 | FlashAttention |
| 32, 256, 1,024, 1,792 × 2 each | 45.63 | 41.16 | 38.86 | 27.80 | 32.74 | Memory-efficient attention |

The new gather issues one index selection each for keys and values per layer. In the two-step trace, `aten::index_select` calls fell from 898 to 114, including two calls outside the gather. The optimized gather accounted for 0.10–0.82 ms of profiled device time per batch step under automatic SDPA. Peak allocated memory for mixed lengths was 3.338 GiB in both paged captures and 4.039 GiB with the dense cache. Automatic SDPA and forced math SDPA reproduced all 128 saved greedy tokens in both cache modes. Transformers eager attention returned non-finite FP16 logits on the first saved fixture, so the benchmark uses PyTorch's math SDPA as the correctness and timing reference.

Run both cache modes from the repository root with the pinned model cached locally.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_attention benchmarks/results/attention-paged.json --cache paged
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_attention benchmarks/results/attention-dense.json --cache dense
```

The before capture used the same script with the engine and cache modules from commit `b36fa6f` on `PYTHONPATH`. New captures require saved-token parity for both timed SDPA modes. Pass `--probe-eager` to include the historical FP16 eager failure as a diagnostic. The JSON preserves the individual samples, peak allocator usage, profiler events, parity results, and cache source hashes.

The follow-up paged HTTP replay matched the previous paged capture's output token IDs for all 276 timed requests and recovered all 1,024 blocks after every round. Compared with that earlier capture, median throughput at eight concurrent 32-token prompts went from 162.5 to 176.5 output tokens/s and at 1,792 tokens from 98.3 to 102.4. At 12 offered requests/s, p95 engine time to first token went from 2.14 to 2.02 seconds. The 4 requests/s trial had similar throughput and p95 time to first token went from 97 to 110 ms. The sustained cases have one timed trial per rate.

## Weight-only quantization

The capture runs the paged worker directly on the RTX 4080 with the pinned Qwen2.5-1.5B-Instruct revision, PyTorch 2.15.0+cu132, Transformers 5.24.1, and optional TorchAO 0.18.0. It converts 196 Transformer linear layers after loading the original checkpoint. Embeddings and the output head retain the original precision. INT8 uses per-row weight scales. INT4 uses group size 128, HQQ, and the tiled CUDA packing format. Both quantized runs use BF16 activations and KV storage, so the unquantized BF16 run controls for that dtype. The KV pool is 448 MiB in every mode.

The timed cases use one 32-token prompt, one 1,792-token prompt, and an eight-request burst containing two prompts at each of 32, 256, 1,024, and 1,792 tokens. Each case has two warmups and five timed rounds with greedy decoding and a 16-token cap. Throughput includes worker admission, prefill, sampling, and decode. Startup uses one load from the cached snapshot in a fresh process per mode, and peak CUDA memory refers to the PyTorch allocator. Quality checks use four saved token fixtures and ten fixed short-answer tasks with answers scored for content and requested format.

| Weights / activations | Ready time | Conversion time | Startup peak | Mixed-eight peak | Short single tokens/s | Long single tokens/s | Mixed-eight tokens/s | Tasks passed | Exact saved sequences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 / FP16 | 2.57 s | 0.00 s | 3.31 GiB | 3.48 GiB | 49.2 | 41.1 | 129.7 | 8/10 | 4/4 |
| BF16 / BF16 | 2.12 s | 0.00 s | 3.31 GiB | 3.48 GiB | 48.4 | 37.0 | 139.4 | 8/10 | 4/4 |
| INT8 / BF16 | 1.66 s | 0.20 s | 3.41 GiB | 2.26 GiB | 31.8 | 29.9 | 95.9 | 8/10 | 1/4 |
| INT4 / BF16 | 6.91 s | 5.63 s | 3.74 GiB | 1.86 GiB | 38.5 | 17.7 | 57.2 | 6/10 | 0/4 |

Versus the BF16 control, INT8 reduced mixed-burst peak allocation by 35% and throughput by 31%. INT4 reduced peak allocation by 47% and throughput by 59%. Both modes load the full checkpoint before conversion, so neither reduced startup peak memory. Startup times are individual observations. On the long single-request case, median time to first token was 101 ms in BF16, 111 ms in INT8, and 464 ms in INT4.

The profiler recorded 196 packed INT4 matrix multiplications in one decode step, one for each converted linear. INT8 used floating-point matrix multiplication with casts and per-row scaling. With FP16 activations that INT8 path produced non-finite logits during prefill of the first saved fixture. INT4's tested packing format rejected FP16, and both variants passed finite-logit checks with BF16. INT8 matched the BF16 task score despite diverging on three saved sequences. INT4 additionally missed the extraction and translation tasks. The ten-task check gives a quality signal for these prompts.

Run from the repository root with the pinned Qwen snapshot cached locally. The temporary install keeps TorchAO outside the serving environment. The `int8-fp16` mode reproduces the compatibility check and records invalid logits without reporting throughput.

```bash
quant_deps=$(mktemp -d)
.venv/bin/python -m pip install --no-deps --target "$quant_deps" torchao==0.18.0
for mode in fp16 bf16 int8 int4 int8-fp16; do
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$quant_deps" \
    .venv/bin/python -m benchmarks.capture_quantization \
    "benchmarks/results/quantization-$mode.json" --mode "$mode"
done
```

## Context scaling, sustained arrivals, and prefill

This capture uses the opt-in continuous worker and its dense Transformers KV caches on the RTX 4080. All three workloads share the pinned FP16 Qwen model and exact 32-, 256-, 1,024-, and 1,792-token prompts. The [raw capture](qwen-rtx4080-scaling-baseline.json) stores the prompt text, workload settings, and samples for comparison with the future GPU block pool.

- **Context and concurrency sweep.** Concurrency 1, 2, 4, and 8 over loopback SSE with a 16-token cap. Each of the 16 cases uses one warmup and three timed rounds. The capture records throughput, latency, and PyTorch peak allocated and reserved GPU memory.
- **Sustained arrivals.** Open-loop schedules of 4 and 12 requests/s with 48 timed requests per rate after eight warmup requests. The plan cycles through the four prompt lengths and alternates 12- and 32-token caps. Actual arrival offsets and failures are recorded. Time to first token is measured from engine submission to first sampling. Queue/admission time runs from submission to prefill and includes tokenization. Inter-token latency comes from consecutive token publications within a request. Client first text and end-to-end latency come from SSE receipt. The p95 values describe these 48-request traces.
- **Prefill only.** Two warmups and seven timed samples per length. The capture includes CPU wall time and CUDA event elapsed time for `ModelRunner.prefill()` with pretokenized inputs. It includes creating the prompt KV cache and first-token logits.

| Prompt tokens | Median prefill wall time | Peak allocated at 8 concurrent requests | Median output throughput at 8 concurrent requests | Median time to first SSE text at 8 concurrent requests |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 16.6 ms | 2.918 GiB | 186.4 tokens/s | 112 ms |
| 256 | 18.8 ms | 3.186 GiB | 182.5 tokens/s | 120 ms |
| 1,024 | 52.3 ms | 3.792 GiB | 123.0 tokens/s | 265 ms |
| 1,792 | 80.0 ms | 4.469 GiB | 102.8 tokens/s | 395 ms |

At 1,792 prompt tokens, increasing concurrency from 1 to 8 raised output throughput from 56.3 to 102.8 tokens/s and peak allocated memory from 3.035 to 4.469 GiB. The raw capture includes results at concurrency 2 and 4 for every prompt length.

| Offered requests/s | Output tokens/s | Median queue/admission | p95 first token | p95 inter-token latency | p95 end-to-end |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 84.3 | 9.9 ms | 96 ms | 51 ms | 930 ms |
| 12 | 146.2 | 1,131 ms | 2,439 ms | 110 ms | 3,471 ms |

All 276 timed HTTP requests completed. The 12 requests/s trace had a maximum client launch delay of 70 ms relative to its scheduled offset. Raw per-request offsets are included so a future replay can verify the applied load.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.capture_scaling_baseline benchmarks/results/qwen-scaling-rerun.json
```
