# MiniVLLM

An educational LLM inference server built in small, inspectable steps. The goal is to understand request scheduling, batching, KV-cache management, GPU execution, and serving—not to reproduce all of vLLM.

In a mixed-load run on an RTX 4080 at 12 JSON requests per second, MiniVLLM's paged continuous backend delivered 189.1 output tokens/s with a p95 engine time to first token of 0.96 s. The case study covers the architecture, the fixed-microbatch baseline, and the Docker deployment. [Portfolio case study](docs/portfolio.md)

Start the server and open [the inference playground](http://127.0.0.1:8000/) to submit prompts, watch two requests stream concurrently, and inspect live engine activity. [Demo and portfolio hosting](docs/demo.md)

## Development environment

Use **WSL2 + Ubuntu 22.04** on Windows, with Python 3.11. Develop and run directly in WSL first; add Docker once the local inference path works. Keep the checkout in the WSL Linux filesystem (for example, `~/projects/mini-vllm`).

The NVIDIA Windows driver provides GPU access inside WSL. Do not install a separate Linux display driver in WSL. Install a CUDA-enabled PyTorch build appropriate for your driver from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install this project:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip --version
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch wheel selected for this machine before the project.
python -m pip install -e ".[dev]"
```

If your virtual environment was created without pip, run `python -m ensurepip --upgrade` inside it.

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

### Backend selection

The default is `continuous-paged`, which serves JSON and SSE through a shared worker with engine-managed GPU KV blocks for Qwen2. Set `MINI_VLLM_BACKEND=continuous` to use the same worker with dense Transformers KV caches, or `MINI_VLLM_BACKEND=microbatch` to replay the fixed-batch HTTP reference.

Both continuous backends admit up to one new prompt per worker iteration, allow 64 waiting requests by default, and return HTTP 429 when the queue is full. Each stream can hold 32 unread tokens before the worker ends it with an SSE error. `timeout_seconds` covers queueing and generation once the model is loaded. [Architecture and request lifecycle](docs/architecture.md)

With either continuous backend, both generation routes accept optional `top_k`, `top_p`, and `seed`. At positive temperatures, omitted filters use the model's generation defaults. Set `top_k=0` or `top_p=1` to disable the corresponding filter. A seed is an unsigned 64-bit integer that initializes the request's own random generator. Seeded sampling repeats with the same model scores and sampling settings. Changing the batch can change the model scores. With `temperature=0`, generation is greedy.

Both continuous backends also accept `"chat": true` to format the prompt as a single user turn using the tokenizer's chat template. The playground selects Chat by default. Requests without the field use raw completion.

Successful generations report `input_tokens`, `output_tokens`, and `finish_reason`. Streaming sends these fields in an `event: usage` record immediately before `event: done` with `data: [DONE]`. A sampled EOS counts as one output token and is omitted from the text. EOS wins if it lands on the last allowed token. Other requests that exhaust their token budget report `length`. A stream that fails reports an error event.

### Live metrics

`GET /metrics` includes queue depth, active requests, failures, cancellations, and paged KV pool occupancy. Queue depth counts requests waiting inside the engine. Active requests are admitted requests using the model. For paged KV storage, reserved blocks include space held for future decoding, and live tokens count committed KV entries. The KV block fields are zero when an engine-managed pool is unavailable. Cancellations count disconnects before a terminal outcome and cancelled generation outcomes once per request. They are included in failures. Timeouts count as failures.

Run the dashboard after starting the server.

```bash
.venv/bin/python -m monitoring.dashboard --watch --interval 1
```

Omit `--watch` for a single JSON snapshot. Use `--url` to point at a different `/metrics` endpoint.

## GPU Docker image

Use a Docker host with NVIDIA GPU passthrough and a driver that supports CUDA 13.2. The image installs Python 3.11.18 and PyTorch 2.15.0 with CUDA 13.2, then starts one Uvicorn worker with the default `continuous-paged` backend.

```bash
docker build -t mini-vllm:local .
docker run --rm --gpus all mini-vllm:local python -c \
  'import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda").item())'
```

With the benchmark Qwen snapshot already cached, mount the Hugging Face Hub cache so the snapshot's symlinks can still reach the shared weight blobs. `MINI_VLLM_MODEL` selects the snapshot for both model and tokenizer.

```bash
hf_hub_cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
qwen_model=models--Qwen--Qwen2.5-1.5B-Instruct
qwen_revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
docker run --rm --gpus all -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=${hf_hub_cache},dst=/hf-hub,readonly" \
  -e HF_HUB_OFFLINE=1 -e "MINI_VLLM_MODEL=/hf-hub/${qwen_model}/snapshots/${qwen_revision}" \
  mini-vllm:local
```

From another terminal, check `GET /health` and send a request to both generation routes using the examples above. The streaming request should end with `event: usage` and `event: done`.

## Project map

- `api/`: FastAPI app, routes, and schemas.
- `api/demo/`: browser playground, recorded request replay, and benchmark views.
- `engine/`: model runner, inference engine, request state, scheduler, and sampling.
- `cache/`: KV cache, block manager, and block table.
- `benchmarks/`: benchmark, load test, and results helpers.
- `monitoring/`: metrics and dashboard client.
- `configs/model_config.yaml`: example runtime settings.
- `docs/`: [architecture and request lifecycle diagrams](docs/architecture.md) and [implementation roadmap](docs/roadmap.md).
- `examples/`: small client examples.
- `tests/`: reserved for unit and integration coverage as components are implemented.

Model weights and benchmark results are local data and are intentionally ignored by Git.
