"""Pick, dedupe, budget and number the chunks the LLM will see; build the prompt."""

from __future__ import annotations

from collections import Counter

from ..config import Config


def assemble_context(candidates: list[dict], cfg: Config) -> list[dict]:
    """
    Choose what the LLM actually sees:
      - at most max_chunks_per_doc chunks from any one document (diversity)
      - stop at k_final chunks or the token budget, whichever comes first
      - number them so the answer can cite [1], [2], ...
    """
    picked: list[dict] = []
    per_doc: Counter = Counter()
    used = 0
    for c in candidates:
        if per_doc[c["doc_id"]] >= cfg.max_chunks_per_doc:
            continue
        n_tok = len(c["text"].split())
        if picked and used + n_tok > cfg.context_token_budget:
            break
        per_doc[c["doc_id"]] += 1
        used += n_tok
        picked.append(c)
        if len(picked) >= cfg.k_final:
            break
    for i, c in enumerate(picked, start=1):
        c["cite"] = i
    return picked


PROMPT_TEMPLATE = """You answer questions using only the sources below.
Cite every claim with the source number in square brackets, like [2].
If the sources do not contain the answer, say you do not know. Do not use outside knowledge.

Sources:
{sources}

Question: {question}
Answer:"""


def build_prompt(question: str, context: list[dict]) -> str:
    sources = "\n\n".join(f"[{c['cite']}] (doc: {c['doc_id']})\n{c['text']}" for c in context)
    return PROMPT_TEMPLATE.format(sources=sources, question=question)
