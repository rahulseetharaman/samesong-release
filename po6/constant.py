from __future__ import annotations

import os
import re

from dotenv import load_dotenv
import httpx
from openai import AsyncOpenAI

load_dotenv()

_GEMINI_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta/openai/'
_OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434/v1')


def resolve_model_name(model_name: str) -> str:
    """Translate local model name to API model name. Identity for now (Ollama)."""
    return model_name


def get_async_client(model_name: str) -> AsyncOpenAI:
    if model_name.startswith('gemini-'):
        return AsyncOpenAI(
            api_key=os.environ['GOOGLE_API_KEY'],
            base_url=_GEMINI_BASE_URL,
        )
    _OLLAMA_PREFIXES = ('qwen', 'hoangquan456/', 'glm', 'llama')
    if any(model_name.startswith(p) for p in _OLLAMA_PREFIXES):
        return AsyncOpenAI(
            api_key='ollama',
            base_url=_OLLAMA_BASE_URL,
            timeout=httpx.Timeout(600.0, connect=30.0),
        )
    return AsyncOpenAI()


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from model output (e.g. Qwen3 thinking mode)."""
    return re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()


class _Completions:
    def __init__(self, router: _RoutingClient) -> None:
        self._router = router

    async def create(self, *, model: str, **kwargs):
        return await get_async_client(model).chat.completions.create(model=resolve_model_name(model), **kwargs)


class _Chat:
    def __init__(self, router: _RoutingClient) -> None:
        self._router = router
        self.completions = _Completions(router)


class _RoutingClient:
    """Drop-in AsyncOpenAI proxy that routes to the right backend based on model name."""

    def __init__(self) -> None:
        self.chat = _Chat(self)


ASYNC_CLIENT = _RoutingClient()
