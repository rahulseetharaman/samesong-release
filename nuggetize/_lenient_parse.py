"""Tolerate local models (e.g. GLM-4) that emit malformed Python list literals.

nuggetizer's create()/assign() prompts ask for a Pythonic list of quoted
strings (e.g. ['support', 'not_support']) and parse the response with
ast.literal_eval. gpt-4o reliably quotes each item; some local models instead
emit bare identifiers (e.g. [support, not_support]) or drop just one quote
mark (e.g. [..., partial_support, not_support, support']), which
ast.literal_eval rejects -- nuggetizer then retries the same prompt up to 500
times before giving up. This patches nuggetizer's ast reference with
increasingly lenient fallback parsers before giving up on a response.
"""
import ast
import re

import nuggetizer.models.nuggetizer as _nuggetizer_module

_BARE_TOKEN_RE = re.compile(r"(?<=[\[,])(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*)(?=[,\]])")


def _quote_bare_tokens(response: str) -> str:
  return _BARE_TOKEN_RE.sub(lambda m: f"{m.group(1)}'{m.group(2)}'{m.group(3)}", response)


def _split_bracket_list(response: str) -> list[str]:
  """Last-resort parse: ignore bracket/quote structure, just split on commas
  and strip stray quote characters from each item. Handles cases like a
  missing opening quote leaving an unmatched trailing quote mark."""
  s = response.strip()
  if s.startswith('['):
    s = s[1:]
  if s.endswith(']'):
    s = s[:-1]
  items = []
  for raw_item in s.split(','):
    item = raw_item.strip().strip('\'"').strip()
    if item:
      items.append(item)
  return items


class _LenientAst:
  @staticmethod
  def literal_eval(response):
    try:
      return ast.literal_eval(response)
    except (ValueError, SyntaxError):
      pass
    try:
      return ast.literal_eval(_quote_bare_tokens(response))
    except (ValueError, SyntaxError):
      pass
    return _split_bracket_list(response)


def patch_nuggetizer_parsing() -> None:
  _nuggetizer_module.ast = _LenientAst()
