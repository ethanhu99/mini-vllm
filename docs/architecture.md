# Architecture and module responsibilities

Request path: HTTP API → tokenizer → engine → scheduler → model runner → sampler → streamed response.

- `api/`: request/response schemas and FastAPI routes; keep transport details out of engine logic.
- `engine/`: orchestration and lifecycle of generation requests.
- `scheduler/`: pending and active sequence selection; begin with FIFO, then add continuous batching.
- `cache/`: KV-cache block allocation, lookup, and release.
- `model_runner/`: current Transformers-backed model loading and single-prompt generation; batched forward passes are a later step.
- `sampling/`: next-token selection and stopping criteria.
- `tokenizer/`: text/token conversion boundary.
- `config.py`: model and runtime configuration.

Keep interfaces small and make a working single-request baseline before adding batching or custom kernels. The initial baseline delegates model execution to Hugging Face Transformers; optimized attention and custom CUDA work are later milestones. Run it with `python examples/run_inference.py "your prompt"` after installing the package in editable mode and installing a CUDA-enabled PyTorch build.
