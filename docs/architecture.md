# Architecture and module responsibilities

Request path: HTTP API → tokenizer → inference engine → scheduler → model runner → sampler → response.

- `api/`: request/response schemas and FastAPI routes; keep transport details out of engine logic.
- `engine/`: model execution, request lifecycle, inference orchestration, scheduling, and sampling.
- `cache/`: KV-cache storage interface and block allocation metadata.
- `benchmarks/`: local benchmark, API load test, and result-summary helpers.
- `monitoring/`: process metrics and a small dashboard client.
- `configs/model_config.yaml`: example model and runtime configuration.

Keep interfaces small and make a working single-request baseline before adding batching or custom kernels. The initial baseline delegates model execution to Hugging Face Transformers; optimized attention and custom CUDA work are later milestones. Run it with `python examples/run_inference.py "your prompt"` after installing the package in editable mode and installing a CUDA-enabled PyTorch build.
