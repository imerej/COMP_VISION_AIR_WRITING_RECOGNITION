"""LLM review of the N-best list with guardrails (README Prompt 14, steps 2-3).

The LLM sees only text (the candidates and the committed text), never images or video.
Providers: ``AnthropicProvider`` (Anthropic Python SDK, key from the environment or an
``ant auth login`` profile) and ``LocalProvider`` (an Ollama-style HTTP server). On any
error, timeout or rejected answer the beam result is kept. Every decision is logged as one
JSON line.

Guardrails (an answer is rejected when):
- its character edit distance from the top hypothesis exceeds ``max_edit_ratio`` x length;
- one of its words is in no hypothesis and not in the unigram list;
- it is not valid JSON of the form {"text": "..."}, or contains characters outside the set.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

SYSTEM_PROMPT = (
    "You correct the output of a handwriting recognizer. A person wrote English text in the "
    "air with one finger. You get up to 10 candidate transcriptions with scores (higher is "
    "better) and the text already written before them. Return the text the person most "
    "likely wrote. Prefer words that appear in the candidates. Change as little as possible. "
    "Keep names and unusual words when a candidate supports them. Do not add punctuation or "
    'new words. Answer with JSON only: {"text": "<corrected text>"}'
)


def user_prompt(committed: str, nbest: list[tuple[str, float]]) -> str:
    lines = [f'Previous text: "{committed}"', "Candidates:"]
    lines += [f'{i}. (score {s:.1f}) "{t}"' for i, (t, s) in enumerate(nbest[:10], 1)]
    return "\n".join(lines)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Provider(Protocol):
    def complete(self, system: str, user: str, timeout_s: float) -> str: ...


class AnthropicProvider:
    """Claude through the Anthropic SDK. Sampling parameters are not sent: current models
    reject non-default temperature; low effort keeps the answer fast."""

    def __init__(self, model: str = "claude-haiku-5-5", effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        r = self.client.with_options(timeout=timeout_s, max_retries=0).messages.create(
            model=self.model, max_tokens=1024, system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}])
        if r.stop_reason == "refusal":
            raise RuntimeError("refused")
        return "".join(b.text for b in r.content if b.type == "text")


class LocalProvider:
    """Ollama ``/api/chat`` (llama.cpp's server offers a compatible endpoint)."""

    def __init__(self, model: str, url: str = "http://localhost:11434/api/chat"):
        self.model, self.url = model, url

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        import urllib.request

        body = json.dumps({"model": self.model, "stream": False, "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as f:
            return json.loads(f.read())["message"]["content"]


@dataclass
class Decision:
    top: str
    answer: str | None
    final: str
    accepted: bool
    reason: str
    seconds: float


def parse_answer(raw: str) -> str | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        t = json.loads(m.group(0)).get("text")
    except (json.JSONDecodeError, AttributeError):
        return None
    return " ".join(t.lower().split()) if isinstance(t, str) else None


def check(answer: str, nbest: list[tuple[str, float]], vocab: set[str],
          max_edit_ratio: float = 0.25, charset: str = "abcdefghijklmnopqrstuvwxyz' ") -> str:
    """'' if the answer passes the guardrails, else the reason."""
    top = nbest[0][0]
    if any(c not in charset for c in answer):
        return "characters outside the set"
    if edit_distance(answer, top) > max_edit_ratio * max(len(top), 1):
        return "too far from the top hypothesis"
    hyp_words = {w for t, _ in nbest for w in t.split()}
    new = [w for w in answer.split() if w not in hyp_words and w not in vocab]
    if new:
        return f"unknown word(s): {' '.join(new)}"
    return ""


class LLMReviewer:
    def __init__(self, provider: Provider, vocab: set[str], max_edit_ratio: float = 0.25,
                 timeout_s: float = 5.0, log_path: str | Path | None = None):
        self.provider, self.vocab = provider, vocab
        self.max_edit_ratio, self.timeout_s = max_edit_ratio, timeout_s
        self.log_path = Path(log_path) if log_path else None

    def review(self, nbest: list[tuple[str, float]], committed: str = "",
               sample_id: str = "") -> Decision:
        if not nbest:
            return Decision("", None, "", False, "empty n-best", 0.0)
        top = nbest[0][0]
        t0 = time.perf_counter()
        answer, reason = None, ""
        try:
            answer = parse_answer(self.provider.complete(SYSTEM_PROMPT,
                                                         user_prompt(committed, nbest),
                                                         self.timeout_s))
            reason = "unparseable answer" if answer is None else \
                check(answer, nbest, self.vocab, self.max_edit_ratio)
        except Exception as e:  # noqa: BLE001 - any provider failure keeps the beam result
            reason = f"error: {type(e).__name__}"
        ok = answer is not None and not reason
        d = Decision(top, answer, answer if ok else top, ok, reason or "accepted",
                     time.perf_counter() - t0)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": sample_id, "committed": committed,
                                    "nbest": nbest[:10], **d.__dict__}) + "\n")
        return d


def over_correction(refs: dict[str, str], before: dict[str, str],
                    after: dict[str, str]) -> dict:
    """Words right before and wrong after / words right before (position-aligned per
    sample when the word counts match, otherwise by bag of words)."""
    right_before = broke = 0
    for i, ref in refs.items():
        rw, bw, aw = ref.split(), before.get(i, "").split(), after.get(i, "").split()
        if len(rw) == len(bw) == len(aw):
            for r, b, a in zip(rw, bw, aw, strict=True):
                right_before += r == b
                broke += r == b and a != r
        else:
            ok = [w for w in bw if w in rw]
            right_before += len(ok)
            broke += sum(1 for w in ok if w not in aw)
    return {"right_before": right_before, "broken": broke,
            "rate": broke / right_before if right_before else 0.0}
