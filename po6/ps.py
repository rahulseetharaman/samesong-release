from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from os import environ
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError
from torch.nn.functional import log_softmax
from transformers import AutoModelForCausalLM, AutoTokenizer

environ['TOKENIZERS_PARALLELISM'] = 'true'

load_dotenv()
MAX_NEW_TOKENS = 5
EMBED_MODEL = 'embeddinggemma:300m-qat-q4_0'
EMBED_BATCH_SIZE = 32
EMBED_TIMEOUT = 8000
EMBED_MAX_RETRIES = 5
EMBED_BACKOFF_MAX = 10
EMBED_MAX_WORKERS = 4  # Number of parallel workers for embeddings


def _create_ollama_client(base_url: str | None = None) -> OpenAI:
  """Create an OpenAI client configured for OLLAMA."""
  kwargs = {'timeout': EMBED_TIMEOUT, 'max_retries': 0}
  if base_url:
    kwargs['base_url'] = base_url
  return OpenAI(**kwargs)


def embed(a: list[str], client: OpenAI | None = None, max_workers: int = 1) -> np.ndarray:
  """Embed a list of texts using OLLAMA. Supports parallel processing."""
  if not a:
    return np.zeros((0, 0), dtype=float)
  
  if client is None:
    client = _create_ollama_client()
  
  vectors: list[list[float]] = []
  
  def _embed_batch(batch: list[str], start_idx: int) -> tuple[int, list[list[float]]]:
    """Embed a single batch with retry logic."""
    attempt = 0
    while True:
      try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch, timeout=EMBED_TIMEOUT)
        return start_idx, [d.embedding for d in resp.data]
      except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
        attempt += 1
        if attempt > EMBED_MAX_RETRIES:
          raise RuntimeError(
            f'Failed to embed batch starting at index {start_idx} after {EMBED_MAX_RETRIES} retries'
          ) from exc
        delay = min(EMBED_BACKOFF_MAX, 2**attempt) + random.random()
        sleep(delay)
      except APIError as exc:
        if exc.status_code and exc.status_code >= 500:
          attempt += 1
          if attempt > EMBED_MAX_RETRIES:
            raise RuntimeError(
              f'Failed to embed batch starting at index {start_idx} after {EMBED_MAX_RETRIES} retries'
            ) from exc
          delay = min(EMBED_BACKOFF_MAX, 2**attempt) + random.random()
          sleep(delay)
        else:
          raise
  
  # Use parallel processing if max_workers > 1
  if max_workers > 1 and len(a) > EMBED_BATCH_SIZE:
    batches = [(a[start : start + EMBED_BATCH_SIZE], start) 
               for start in range(0, len(a), EMBED_BATCH_SIZE)]
    batch_results: dict[int, list[list[float]]] = {}
    
    with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as executor:
      futures = {executor.submit(_embed_batch, batch, start): start for batch, start in batches}
      for future in as_completed(futures):
        start_idx, batch_vectors = future.result()
        batch_results[start_idx] = batch_vectors
    
    # Reconstruct vectors in order
    for start in range(0, len(a), EMBED_BATCH_SIZE):
      vectors.extend(batch_results[start])
  else:
    # Sequential processing (original behavior)
    for start in range(0, len(a), EMBED_BATCH_SIZE):
      batch = a[start : start + EMBED_BATCH_SIZE]
      _, batch_vectors = _embed_batch(batch, start)
      vectors.extend(batch_vectors)
  
  return np.asarray(vectors, dtype=float)


def norm_str(s: str) -> str:
  return ' '.join((s or '').strip().split())


class PromptSensitivity:
  def __init__(self, model_id: str, ollama_host: str | None = None, ollama_port: int | None = None, ollama_base_url: str | None = None, embed_max_workers: int = 1) -> None:
    """
    Initialize PromptSensitivity with optional OLLAMA configuration.
    
    Args:
      model_id: HuggingFace model identifier
      ollama_host: OLLAMA host (default: localhost)
      ollama_port: OLLAMA port (default: 11434)
      ollama_base_url: Full OLLAMA base URL (overrides host/port if provided)
      embed_max_workers: Number of parallel workers for embeddings (default: 1)
    """
    self.tok = AutoTokenizer.from_pretrained(model_id)
    self.lm = AutoModelForCausalLM.from_pretrained(model_id, device_map='auto')
    self.device = self.lm.device
    self.pad = self.tok.pad_token_id
    
    # Configure OLLAMA client
    if ollama_base_url:
      base_url = ollama_base_url
    elif ollama_host or ollama_port:
      host = ollama_host or 'localhost'
      port = ollama_port or 11434
      base_url = f'http://{host}:{port}/v1'
    else:
      # Use environment variable or default
      base_url = environ.get('OPENAI_API_BASE')
    
    self.embed_client = _create_ollama_client(base_url)
    self.embed_max_workers = embed_max_workers

  @torch.inference_mode()
  def gen(self, prompt: str) -> tuple[list[int], str]:
    batch = self.tok(prompt, return_tensors='pt').to(self.device)
    tokens = self.lm.generate(**batch, pad_token_id=self.pad, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)[
      0, batch.input_ids.size(1) :
    ]
    return tokens.tolist(), self.tok.decode(tokens, skip_special_tokens=False)

  @torch.inference_mode()
  def log_prob(self, prompt_tokens: list[int], an_tokens: list[int]) -> float:
    an = torch.tensor(an_tokens, device=self.device)
    return (
      log_softmax(self.lm(torch.tensor([prompt_tokens + an_tokens], device=self.device)).logits[0], dim=-1)[
        torch.arange(an.numel(), device=self.device) + len(prompt_tokens) - 1, an
      ]
      .sum()
      .item()
    )

  def response_distribution_entropy(self, texts: Iterable[str]) -> dict:
    normed = [norm_str(t) for t in texts]
    counts = Counter(normed)
    n = sum(counts.values())
    if n == 0:
      return {'entropy': 0.0, 'entropy_norm': 0.0, 'unique': 0, 'n': 0, 'counts': {}}
    p = np.array([c / n for c in counts.values()], dtype=float)
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    k = len(p)
    entropy_norm = float(entropy / math.log(k)) if k > 1 else 0.0
    return {
      'entropy': entropy,
      'entropy_norm': entropy_norm,
      'unique': k,
      'n': n,
    }

  def avg_cos_sim(self, texts: Iterable[str]) -> float:
    texts = [norm_str(t) for t in texts]
    if len(texts) <= 1:
      return 1.0
    X = embed(texts, client=self.embed_client, max_workers=self.embed_max_workers)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    S = X @ X.T
    n = S.shape[0]
    iu = np.triu_indices(n, k=1)
    return float(S[iu].mean()) if iu[0].size else 1.0

  def score_with_gen(self, prompts: list[str]) -> tuple[list[str], float, dict, float]:
    t0 = perf_counter()
    tokens, ans = zip(*(self.gen(p) for p in prompts), strict=True)
    mat = [[self.log_prob(p, r) for r in tokens] for p in self.tok(prompts).input_ids]
    n = len(prompts)
    sen = sum(abs(value - row[j]) / len(tokens[j]) for j, row in enumerate(mat) for value in row) / (n * (n - 1))
    rde = self.response_distribution_entropy(ans)
    avg_cos = self.avg_cos_sim(ans)
    print(f'{sen:.4f} | {perf_counter() - t0:.3f}s')
    return list(ans), sen, rde, avg_cos

  def from_prompt_sets(self, prompt_sets: list[list[str]]) -> dict:
    out_data = []
    posix_vals, rde_norm_vals, avg_cos_vals = [], [], []
    for prompts in prompt_sets:
      answers, sen, rde, avg_cos = self.score_with_gen(prompts)
      out_data.append({
        'pairs': [{'prompt': p, 'answer': a} for p, a in zip(prompts, answers, strict=True)],
        'sen': sen,
        'rde': rde,
        'avg_cosine': avg_cos,
      })
      posix_vals.append(sen)
      rde_norm_vals.append(rde['entropy_norm'])
      avg_cos_vals.append(avg_cos)
    return {
      'data': out_data,
      'posix': float(sum(posix_vals) / len(posix_vals)) if posix_vals else 0.0,
      'rde_norm': float(sum(rde_norm_vals) / len(rde_norm_vals)) if rde_norm_vals else 0.0,
      'avg_cosine': float(sum(avg_cos_vals) / len(avg_cos_vals)) if avg_cos_vals else 0.0,
    }

  def from_pair_sets(self, pair_sets: list[list[dict]], output_dir: str | Path | None = None) -> dict:
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
      out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    posix_vals, rde_norm_vals, avg_cos_vals = [], [], []
    for p_idx, pairs in enumerate(pair_sets):
      file_path = (out_dir / f'pairset_{p_idx:03}.json') if out_dir is not None else None
      if file_path is not None and file_path.is_file():
        try:
          cached_result = json.loads(file_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
          cached_result = None
        if cached_result is not None:
          results.append(cached_result)
          posix_vals.append(float(cached_result.get('sen', 0.0)))
          rde = cached_result.get('rde') or {}
          rde_norm_vals.append(float(rde.get('entropy_norm', 0.0)))
          avg_cos_vals.append(float(cached_result.get('avg_cosine', 0.0)))
          print(f'{p_idx:03} | cached')
          continue
      t0 = perf_counter()
      prompts = [p['prompt'] for p in pairs]
      answers_txt = [p['answer'] for p in pairs]
      prompt_tok = self.tok(prompts).input_ids
      ans_tok = [self.tok(a, add_special_tokens=False)['input_ids'] for a in answers_txt]
      mat = [[self.log_prob(p_t, r_t) for r_t in ans_tok] for p_t in prompt_tok]
      n = len(prompts)
      sen = sum(abs(value - row[j]) / max(1, len(ans_tok[j])) for j, row in enumerate(mat) for value in row) / (
        n * (n - 1)
      )
      rde = self.response_distribution_entropy(answers_txt)
      avg_cos = self.avg_cos_sim(answers_txt)
      result = {
        'pairs': pairs,
        'sen': sen,
        'rde': rde,
        'avg_cosine': avg_cos,
      }
      results.append(result)
      if out_dir is not None:
        file_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
      posix_vals.append(sen)
      rde_norm_vals.append(rde['entropy_norm'])
      avg_cos_vals.append(avg_cos)
      print(f'{p_idx:03} | {sen:.4f} | {perf_counter() - t0:.3f}s')
    return {
      'data': results,
      'posix': float(sum(posix_vals) / len(posix_vals)) if posix_vals else 0.0,
      'rde_norm': float(sum(rde_norm_vals) / len(rde_norm_vals)) if rde_norm_vals else 0.0,
      'avg_cosine': float(sum(avg_cos_vals) / len(avg_cos_vals)) if avg_cos_vals else 0.0,
    }
