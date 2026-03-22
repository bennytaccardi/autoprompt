"""Abstract LLMProvider and EmbeddingProvider interfaces."""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    async def complete(self, system: str, user: str, model: str) -> str:
        """Send a chat completion request and return the response text."""
        ...


class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        """Embed a list of texts and return their vector representations."""
        ...
