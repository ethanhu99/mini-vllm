# MiniVLLM

An educational LLM inference server built in small, inspectable steps. The goal is to understand request scheduling, batching, KV-cache management, GPU execution, and serving—not to reproduce all of vLLM.

## Development environment

Use **WSL2 + Ubuntu 22.04** on Windows, with Python 3.11. Develop and run directly in WSL first; add Docker once the local inference path works. Keep the checkout in the WSL Linux filesystem (for example, `~/projects/mini-vllm`).

The NVIDIA Windows driver provides GPU access inside WSL. Do not install a separate Linux display driver in WSL. Install a CUDA-enabled PyTorch build appropriate for your driver from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install this project:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch wheel selected for this machine before the project.
python -m pip install -e ".[dev]"
```

Check that PyTorch sees the GPU with `python -c "import torch; print(torch.cuda.is_available())"`. The project uses the CUDA runtime supplied by the selected PyTorch build; a separate CUDA Toolkit is only needed later for compiling custom CUDA code.

Install a CUDA-enabled PyTorch build using the official selector before installing the project. Then run a prompt (the first launch downloads model weights from Hugging Face):

```bash
python examples/run_inference.py "Explain KV caching in one paragraph."
```

You can select another model/device or adjust generation with `--model`, `--device`, `--dtype`, `--max-new-tokens`, and `--temperature`. Use `--device cpu --dtype float32` for a CPU smoke run. The baseline reports model load time and total generation time; generation time covers prompt processing and token generation, so the displayed tokens/second is generated tokens divided by that total.

## Inference API

Start the FastAPI server from the project root:

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

The model loads on the first generation request. Use `POST /generate` for a complete response, `POST /generate/stream` for server-sent text events, `GET /health` for the process health check, and `GET /metrics` for request/token counters and CUDA memory. Generation requests accept `prompt`, `max_tokens`, `temperature`, and optional `timeout_seconds`.

```bash
curl http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain KV caching briefly.","max_tokens":64}'
```

For streaming, add `-N` and use `/generate/stream` with the same JSON body.

### Continuous batching in development

Enable the shared worker for JSON and streaming requests with:

```bash
MINI_VLLM_BACKEND=continuous uvicorn api.server:app --host 127.0.0.1 --port 8000
```

The default is `microbatch`, which preserves the HTTP benchmark reference. Use `MINI_VLLM_BACKEND=continuous-paged` to run the same shared worker with engine-managed KV blocks for Qwen2. The `continuous` backend keeps Transformers KV caches for comparison. Both continuous backends admit up to one new prompt per worker iteration, allow 64 waiting requests by default, and return HTTP 429 when the queue is full. Each stream can hold 32 unread tokens before the worker ends it with an SSE error. `timeout_seconds` covers queueing and generation once the model is loaded. [Architecture and request lifecycle](docs/architecture.md)

With either continuous backend, both generation routes accept optional `top_k`, `top_p`, and `seed`. At positive temperatures, omitted filters use the model's generation defaults. Set `top_k=0` or `top_p=1` to disable the corresponding filter. A seed is an unsigned 64-bit integer that initializes the request's own random generator. With `temperature=0`, generation is greedy.

Successful generations report `input_tokens`, `output_tokens`, and `finish_reason`. Streaming sends these fields in an `event: usage` record immediately before `event: done` with `data: [DONE]`. A sampled EOS counts as one output token and is omitted from the text. EOS wins if it lands on the last allowed token. Other requests that exhaust their token budget report `length`. A stream that fails reports an error event.

## Next milestones

1. Add a request/sequence representation and a simple FIFO scheduler.
2. Add a baseline KV cache, then block-based allocation and reuse.
3. Batch active sequences and implement continuous scheduling.
4. Measure time to first token, throughput under concurrency, and GPU memory.

## Project map

- `api/`: FastAPI app, routes, and schemas.
- `engine/`: model runner, inference engine, request state, scheduler, and sampling.
- `cache/`: KV cache, block manager, and block table.
- `benchmarks/`: benchmark, load test, and results helpers.
- `monitoring/`: metrics and dashboard client.
- `configs/model_config.yaml`: example runtime settings.
- `docs/`: [architecture and request lifecycle diagrams](docs/architecture.md) and [implementation roadmap](docs/roadmap.md).
- `examples/`: small client examples.
- `tests/`: reserved for unit and integration coverage as components are implemented.

Model weights and benchmark results are local data and are intentionally ignored by Git. Docker is an optional packaging step; the initial `Dockerfile` is a starting point and requires GPU-enabled Docker support on the host.
