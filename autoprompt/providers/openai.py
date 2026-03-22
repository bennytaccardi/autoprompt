"""OpenAI implementation of LLMProvider and EmbeddingProvider."""

import logging

from openai import AsyncOpenAI

from autoprompt.providers.base import EmbeddingProvider, LLMProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider, EmbeddingProvider):
    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key)

    async def complete(self, system: str, user: str, model: str) -> str:
        logger.debug("LLM complete: model=%s", model)
        response = await self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("OpenAI returned an empty completion")
        return content

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        logger.debug("Embedding %d texts: model=%s", len(texts), model)
        response = await self._client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in response.data]
