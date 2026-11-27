import json
import os
import urllib.request
import urllib.error
from typing import Any


def _extract_query(request: dict[str, Any]) -> tuple[str, str | None]:
    q = request.get("query", request)

    if isinstance(q, dict):
        qid = q.get("qid") or q.get("id") or q.get("query_id")
        text = (
            q.get("text")
            or q.get("query")
            or q.get("question")
            or q.get("title")
            or ""
        )
        return str(text), str(qid) if qid is not None else None

    return str(q), None


def _extract_candidates(request: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Tries common RAG input schemas:
      request["candidates"]
      request["documents"]
      request["ctxs"]
      request["retrieved"]
      request["hits"]
      request["search_results"]
    """
    keys = ["candidates", "documents", "ctxs", "retrieved", "hits", "search_results", "results"]

    for key in keys:
        val = request.get(key)
        if isinstance(val, list):
            return val

    # Sometimes candidates are nested under retrieval
    retrieval = request.get("retrieval") or request.get("retrieved_docs")
    if isinstance(retrieval, dict):
        for key in keys:
            val = retrieval.get(key)
            if isinstance(val, list):
                return val

    return []


def _candidate_text(doc: Any) -> str:
    if isinstance(doc, str):
        return doc

    if not isinstance(doc, dict):
        return str(doc)

    # Unwrap nested doc structure: {"docid": ..., "score": ..., "doc": {"title", "segment"}}
    nested = doc.get("doc")
    if isinstance(nested, dict):
        doc = nested

    title = doc.get("title") or doc.get("doc_title") or ""
    text = (
        doc.get("text")
        or doc.get("segment")
        or doc.get("contents")
        or doc.get("content")
        or doc.get("passage")
        or doc.get("body")
        or doc.get("snippet")
        or ""
    )

    if title and text:
        return f"{title}\n{text}"
    return str(text or title or doc)


def _build_prompt(query: str, candidates: list[dict[str, Any]], rank: int) -> str:
    selected = candidates[:rank] if rank > 0 else candidates

    context_blocks = []
    for i, doc in enumerate(selected, start=1):
        context_blocks.append(f"[Document {i}]\n{_candidate_text(doc)}")

    context = "\n\n".join(context_blocks) if context_blocks else "No retrieved documents provided."

    return f"""You are a retrieval-augmented question answering system.

Answer the question using only the provided documents when possible.
If the documents do not contain enough information, say that the provided context is insufficient.

Question:
{query}

Retrieved documents:
{context}

Answer:"""


def _call_ollama(prompt: str, model: str, max_output_tokens: int) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_output_tokens,
        },
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "")
    except urllib.error.URLError as e:
        raise RuntimeError(
            "Failed to call Ollama. Make sure Ollama is running with `ollama serve` "
            f"and the model is available via `ollama pull {model}`."
        ) from e


def _call_openai_compatible(prompt: str, model: str, max_output_tokens: int) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "max_tokens": max_output_tokens,
    }

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI-compatible API call failed: {err}") from e


def retrieve_and_generate(
    request: dict[str, Any],
    max_output_tokens: int = 16384,
    model: str = "gemma3:latest",
    rank: int = 2,
    no_think: bool = False,
) -> dict[str, Any]:
    """
    Drop-in replacement for:

        from ragnaroc.retrieve_and_generate import retrieve_and_generate

    Expected usage:

        response = retrieve_and_generate(
            request=req,
            max_output_tokens=512,
            model="gemma3:latest",
            rank=2,
        )
    """

    query, qid = _extract_query(request)
    candidates = _extract_candidates(request)
    prompt = _build_prompt(query=query, candidates=candidates, rank=rank)
    if no_think:
        prompt = "/no_think\n" + prompt

    # Your script maps gemini-* to OpenAI-compatible Gemini endpoint.
    # Also use OpenAI-compatible API if OPENAI_API_KEY is explicitly set and model does not look like Ollama.
    if model.startswith("gemini-") or model.startswith("gpt-") or os.environ.get("OPENAI_BASE_URL"):
        answer = _call_openai_compatible(prompt, model, max_output_tokens)
    else:
        answer = _call_ollama(prompt, model, max_output_tokens)

    return {
        "query": {
            "qid": qid,
            "text": query,
        },
        "answer": answer,
        "model": model,
        "rank": rank,
        "used_contexts": candidates[:rank] if rank > 0 else candidates,
    }