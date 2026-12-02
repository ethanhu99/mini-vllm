# Architecture and module responsibilities

## Baseline and default architecture

The baseline is the serving path measured in the [RTX 4080 capture](../benchmarks/qwen-rtx4080-baseline.json). The default backend uses continuous batching, GPU KV storage, and per-request sampling. [Implementation roadmap](roadmap.md)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 26, "rankSpacing": 28, "padding": 10}}}%%
flowchart TB
    subgraph Baseline["Baseline serving path"]
        direction LR
        BAPI["JSON and SSE routes"]
        BQueue["JSON microbatch queue<br/>Separate SSE path"]
        BRunner["ModelRunner<br/>Shared model lock"]
        BHF["Transformers generate()<br/>Qwen, KV cache and sampling"]
        BAPI --> BQueue --> BRunner --> BHF
    end

    subgraph Target["Default serving path"]
        direction LR
        FAPI["JSON and SSE routes"]
        FQueue["One bounded queue"]
        FWorker["GPU worker<br/>Continuous scheduler"]
        FRunner["ModelRunner<br/>Qwen prefill and decode"]
        FCache["MiniVLLM<br/>GPU KV blocks"]
        FSample["MiniVLLM<br/>Per-request sampler"]
        FAPI --> FQueue --> FWorker --> FRunner
        FRunner <--> FCache
        FRunner --> FSample
    end
    Baseline ~~~ Target
```

Transformers loads Qwen and its tokenizer in both paths. The default engine owns generation, cache storage, and token selection.

## Baseline request lifecycle

```mermaid
%%{init: {"sequence": {"wrap": true, "width": 100, "actorMargin": 36, "messageMargin": 24, "mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client
    participant API as API routes
    participant E as Inference engine
    participant S as Scheduler
    participant R as ModelRunner
    participant HF as Transformers

    C->>API: POST prompt and generation settings
    API->>E: Load engine on first use and dispatch
    alt POST /generate
        E->>E: Collect for up to 10 ms
        E->>S: Admit waiting requests in FIFO order
        S-->>E: Fixed set of admitted requests
        E->>R: Lock model and run generate() or generate_batch()
        R->>R: Tokenize prompts and pad if batched
        R->>HF: Generate to completion
        HF-->>R: Completed token sequences
        R-->>E: Decoded results
        E-->>API: Resolve each request result
        API-->>C: Complete JSON response
    else POST /generate/stream
        API-->>C: SSE request event
        E->>R: Hold model lock and call stream()
        R->>R: Tokenize prompt
        R->>HF: Generate with a text streamer
        loop As text fragments become available
            HF-->>R: Text fragment
            R-->>API: Yield fragment through the engine
            API-->>C: SSE token event
        end
        API-->>C: SSE done event
    end
```

Requests in a baseline JSON microbatch share `max_tokens` and `temperature`. A request that arrives during a model call waits for the next model execution slot. Select this path with `MINI_VLLM_BACKEND=microbatch`. The `continuous` override uses the shared worker with per-request Transformers caches. The default `continuous-paged` backend uses the engine's KV block pool and temporary dense attention reads. [Runner](../engine/model_runner.py) · [Shared worker](../engine/continuous_engine.py)

The microbatch backend cancels a stream on timeout or disconnect and releases its model slot after the in-flight iterator step ends. Fixed JSON batches check each request's cancellation signal between tokens. A cancelled row stops accumulating output while other rows can finish. On shutdown, the worker rejects queued requests, waits for the active call, and exits.

## Default request lifecycle

```mermaid
%%{init: {"sequence": {"wrap": true, "width": 100, "actorMargin": 36, "messageMargin": 24, "mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client
    participant API as FastAPI routes
    participant W as Shared GPU worker
    participant R as ModelRunner
    participant K as GPU KV block pool
    participant S as Per-request sampler

    C->>API: POST /generate or /generate/stream
    API->>W: Submit to bounded queue with deadline
    W->>W: Tokenize and check budget
    W->>K: Reserve blocks at admission
    W->>R: prefill(prompt tokens)
    R->>K: Write prompt keys and values
    R-->>W: First-token logits
    W->>S: Sample using request settings
    S-->>W: First token ID
    W-->>API: Publish first token to this request
    loop Each worker iteration while this request is active
        Note over W,R: Retire finished requests and admit queued work as slots free up
        W->>R: Decode active requests together
        R->>K: Read history and append new keys and values
        R-->>W: Next-token logits for each active request
        W->>S: Select one token per request
        S-->>W: Token IDs
        W-->>API: Publish this request's next token
        opt SSE client and decoded text is available
            API-->>C: Send text fragment
        end
    end
    W->>K: Release blocks on finish, cancellation, or failure
    W-->>API: Publish terminal status
    API-->>C: Complete JSON or end the SSE stream
```

The API assembles JSON from a request’s token events. For SSE, it can send a text fragment as soon as the first token decodes to visible text. The worker checks cancellation and deadlines at safe boundaries and applies EOS and token limits after sampling, including the first token. If short request B finishes while long request A is decoding, queued request C can take B's slot and start generating while A continues. [Continuous batching and GPU cache plan](roadmap.md#3-implement-continuous-batching)

## Module responsibilities

- `api/` defines request and response schemas and serves JSON and SSE routes.
- `engine/` owns request state, inference orchestration, scheduling, model execution, and sampling.
- `cache/` defines KV-cache storage and block allocation metadata.
- `benchmarks/` captures baselines and provides latency and load-test helpers.
- `monitoring/` provides process metrics and a small dashboard client.
- `configs/model_config.yaml` provides example model and runtime configuration.

To try the single-request CLI, run `python examples/run_inference.py "your prompt"` after installing the package in editable mode and installing a CUDA-enabled PyTorch build.
