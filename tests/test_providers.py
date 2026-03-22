"""Tests for autoprompt.providers."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from autoprompt.providers.openai import OpenAIProvider


@pytest.fixture
def provider() -> OpenAIProvider:
    return OpenAIProvider(api_key="test-key")


@pytest.mark.asyncio
async def test_complete_returns_content(provider: OpenAIProvider) -> None:
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "positive"

    with patch.object(provider._client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
        result = await provider.complete(system="You are a classifier.", user="great product", model="gpt-4o-mini")

    assert result == "positive"


@pytest.mark.asyncio
async def test_complete_raises_on_empty_content(provider: OpenAIProvider) -> None:
    mock_response = MagicMock()
    mock_response.choices[0].message.content = None

    with patch.object(provider._client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
        with pytest.raises(ValueError, match="empty completion"):
            await provider.complete(system="sys", user="usr", model="gpt-4o-mini")


@pytest.mark.asyncio
async def test_embed_returns_vectors(provider: OpenAIProvider) -> None:
    vec_a = [0.1, 0.2, 0.3]
    vec_b = [0.4, 0.5, 0.6]

    mock_item_a = MagicMock()
    mock_item_a.embedding = vec_a
    mock_item_b = MagicMock()
    mock_item_b.embedding = vec_b

    mock_response = MagicMock()
    mock_response.data = [mock_item_a, mock_item_b]

    with patch.object(provider._client.embeddings, "create", new=AsyncMock(return_value=mock_response)):
        result = await provider.embed(["hello", "world"], model="text-embedding-3-small")

    assert result == [vec_a, vec_b]


@pytest.mark.asyncio
async def test_embed_empty_list(provider: OpenAIProvider) -> None:
    mock_response = MagicMock()
    mock_response.data = []

    with patch.object(provider._client.embeddings, "create", new=AsyncMock(return_value=mock_response)):
        result = await provider.embed([], model="text-embedding-3-small")

    assert result == []
