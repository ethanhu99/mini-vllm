"""High-level interface for the initial single-request inference path."""

from collections.abc import Callable, Iterator
from threading import Event, Lock

from engine.config import EngineConfig
from engine.model_runner import GenerationResult, ModelRunner


class InferenceEngine:
    """Owns the model runner and exposes prompt-to-completion generation."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.model_runner = ModelRunner(self.config)
        self._execution_lock = Lock()

    @property
    def model_load_time_seconds(self) -> float:
        return self.model_runner.model_load_time_seconds

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
    ) -> GenerationResult:
        """Generate one completion and return its text and timing metrics."""
        with self._execution_lock:
            return self.model_runner.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cancellation_event=cancellation_event,
            )

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
        token_callback: Callable[[int], None] | None = None,
        input_token_callback: Callable[[int], None] | None = None,
    ) -> Iterator[str]:
        """Yield text fragments while holding the single model execution slot."""
        with self._execution_lock:
            yield from self.model_runner.stream(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cancellation_event=cancellation_event,
                token_callback=token_callback,
                input_token_callback=input_token_callback,
            )


LLMEngine = InferenceEngine
