# MiniVLLM on one GPU

MiniVLLM is an educational inference server that runs Qwen2.5-1.5B-Instruct on one NVIDIA GPU. I built a continuous scheduler, a paged key-value (KV) cache, and a per-request sampler to study how serving decisions affect throughput and latency. On an RTX 4080 at **12 JSON requests per second**, the paged continuous backend delivered **189.1 output tokens/s** compared with **149.6** for fixed microbatching. Its p95 engine time to first token fell from **2.62 s to 0.96 s**. [Benchmark setup and results](../benchmarks/README.md#fixed-microbatching-and-paged-continuous-batching)

## How a request moves through the server

The JSON and server-sent events (SSE) endpoints submit requests to the same bounded queue. A single GPU worker admits queued requests when slots and cache capacity are available. It runs the new prompt's prefill, then advances the already active requests one token at a time in a shared decode batch. It can admit another request while those requests are still decoding.

The KV cache stores attention keys and values on the GPU so the model can reuse them on later decode steps. Each request holds a table of blocks from a shared pool. The runner gathers the histories for attention, appends new keys and values, and passes each request's logits to its sampler. The worker returns reserved blocks to the pool on completion, cancellation, or failure. [Architecture and request-flow diagram](architecture.md#default-request-lifecycle)

![Measured SSE timeline showing request 2 admitted during request 1's decode and producing a token before request 1's last token](assets/request-timeline.png)

In this 12 requests/s SSE trial, the second request was admitted at **96 ms** and reached its first sampled token at **113 ms**, measured from the first request's submission to the engine. The first request sampled its last token at **267 ms**. This is one measured example of continuous admission. [Timing and report reproduction](../benchmarks/README.md#benchmark-report)

## What the benchmark showed

The mixed JSON workload used FP16 Qwen2.5-1.5B-Instruct on an RTX 4080, with 48 requests per trial and three measured trials per backend after warmup. Prompt lengths ranged from 32 to 1,792 tokens and output caps were 12 or 32 tokens. Throughput is the median across trials. Engine time to first token runs from engine submission to token sampling. Client time to first visible SSE text runs from HTTP launch to receipt of the first nonempty text fragment. [Workload and metric definitions](../benchmarks/README.md#queue-token-timing-and-gpu-activity)

| Metric | Fixed microbatching | Paged continuous batching |
| --- | ---: | ---: |
| Median output tokens/s | 149.6 | 189.1 |
| p95 engine time to first token | 2.62 s | 0.96 s |
| p95 time between sampled tokens | 23 ms | 104 ms |

At this load, paged continuous batching started responses sooner and produced more tokens overall. Fixed microbatching had shorter gaps between tokens once generation began. In an earlier simultaneous four-request burst, fixed microbatching reached **237.8 tokens/s** and **dense continuous batching** reached **161.0 tokens/s**. All four requests fit in a single fixed batch in that experiment. The dense backend used the Transformers cache adapter. [Mixed load](../benchmarks/README.md#fixed-microbatching-and-paged-continuous-batching) · [Four-request burst](../benchmarks/README.md#continuous-batching-over-http)

## Deployment and replication

The same FP16 paged backend ran in native WSL and in Docker on the RTX 4080. Median throughput was within **5%** across the mixed workloads. Each deployment completed **724 timed requests with zero failures**, and each trial returned all **1,024 KV blocks** to the pool. One native JSON response used different wording with the same token counts and finish reason. The harness used loopback HTTP in each environment, and some indirect dependencies differed. These figures describe the two tested deployments. [Native WSL and Docker results](../benchmarks/README.md#native-wsl-and-docker)

To try the server, start the GPU image and run the example JSON client or the SSE request from the README. The benchmark instructions replay the same pinned model and request mix. The results cover one Qwen checkpoint on one RTX 4080. [Start the server](../README.md#gpu-docker-image) · [Example client](../examples/client.py) · [Replay the comparison](../benchmarks/README.md#fixed-microbatching-and-paged-continuous-batching)
