# MiniVLLM demo

The live console streams prompts through the inference API, polls engine metrics, and includes a two-request batching demo. The portfolio build shows the architecture, measured replay, and benchmark comparisons from the same frontend.

## Local playground

Start FastAPI from the repository root with the GPU environment installed.

```bash
.venv/bin/python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The first generation loads the model. Start with a single preset, then select **Run two requests**. The overlap message is based on the text events this browser received. The live engine counters describe the whole process. The **Engine** view uses measured worker timestamps from a separate recorded trial.

## Scheduled live session

Build the GPU image and cache the pinned model snapshot. Start the container from WSL with a fresh shared passcode. [GPU image setup](../README.md#gpu-docker-image)

```bash
export MINI_VLLM_DEMO_PASSCODE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
hf_hub_cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
qwen_snapshot=models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
docker run --rm --detach --name mini-vllm-demo --gpus all -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=${hf_hub_cache},dst=/hf-hub,readonly" \
  -e MINI_VLLM_DEMO_PASSCODE -e HF_HUB_OFFLINE=1 \
  -e "MINI_VLLM_MODEL=/hf-hub/${qwen_snapshot}" -e MINI_VLLM_BACKEND=continuous-paged \
  mini-vllm:local
```

Warm the worker before sharing the URL.

```bash
curl --fail-with-body http://127.0.0.1:8000/generate \
  -H "Authorization: Bearer ${MINI_VLLM_DEMO_PASSCODE}" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":1,"temperature":0}'
```

Demo mode gates both generation routes and `/metrics`. The single Uvicorn worker allows 12 authenticated generation starts per rolling minute and four concurrent HTTP generation requests, including open streams. The server accepts prompts up to 8 KiB and outputs up to 256 tokens. The request deadline covers queueing and generation after model load. The browser holds the passcode in memory for the current page.

1. Open `http://127.0.0.1:8000/` in Windows to confirm it reaches the WSL container.
2. On the Windows host, start `tailscale funnel 8000` in a foreground terminal. Share the HTTPS URL and the passcode separately. [Tailscale Funnel setup](https://tailscale.com/docs/use-cases/application-testing/share-local-dev-server-with-internet)
3. From a device outside your network, verify that the page requires the passcode, text arrives over time, and stopping one of the two streams leaves the other running. After both requests end, confirm active requests, queue depth, and reserved KV blocks return to zero.
4. Stop Funnel with Ctrl+C, verify the external URL closes, then run `docker stop mini-vllm-demo` in WSL. Clear the passcode with `unset MINI_VLLM_DEMO_PASSCODE`.

## Portfolio site

In the repository's **Settings → Pages**, choose **GitHub Actions** as the source. The [portfolio workflow](../.github/workflows/portfolio.yml) deploys changes to the website on `main` and can also run manually from **Actions → Publish portfolio**. Use the deployment URL shown by GitHub on your resume. [GitHub Pages publishing setup](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Preview the portfolio locally under a project subpath.

```bash
portfolio_preview="$(mktemp -d)"
python3 scripts/build_portfolio.py "$portfolio_preview/mini-vllm"
python3 -m http.server 8010 --bind 127.0.0.1 --directory "$portfolio_preview"
```

Open [http://127.0.0.1:8010/mini-vllm/](http://127.0.0.1:8010/mini-vllm/). Engine and Benchmarks work independently of FastAPI.

The replay asset contains the two selected requests' timings and capture metadata. Regenerate it from the saved SSE capture with the exporter.

```bash
python3 -m scripts.export_demo_replay \
  benchmarks/results/qwen-step3-load-sse-rtx4080.json api/demo/assets/replay.json
```

The checked-in capture checksum and trial IDs identify the measured run. See [the benchmark instructions](../benchmarks/README.md#benchmark-report) to produce a fresh capture.

## Demo checks

Run the API and packaging-facing tests with `.venv/bin/python -m pytest tests/test_demo.py`. For the headless browser checks, install Playwright and its Chromium browser in a development environment, then run `python tests/browser_demo.py`. These checks use local fixture streams and cover request errors, cancellation, overlap, and portfolio navigation without model weights.
