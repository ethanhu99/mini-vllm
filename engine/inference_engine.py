"""High-level interface for the initial single-request inference path."""

from engine.config import EngineConfig
from engine.model_runner import GenerationResult, ModelRunner


class InferenceEngine:
    """Owns the model runner and exposes prompt-to-completion generation."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.model_runner = ModelRunner(self.config)

    @property
    def model_load_time_seconds(self) -> float:
        return self.model_runner.model_load_time_seconds

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Generate one completion and return its text and timing metrics."""
        return self.model_runner.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )


LLMEngine = InferenceEngine
