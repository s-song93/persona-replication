"""OpenAI-compatible chat client for a vLLM server, and a resumable JSONL job runner.

* :class:`GenerationConfig` holds the sampling settings (thinking on/off is passed
  through ``chat_template_kwargs``; ``top_k`` via ``extra_body``, both vLLM extensions).
* :class:`VLLMClient.chat` sends one request with retries and returns the answer text,
  the separated reasoning (vLLM ``--reasoning-parser qwen3``), usage and latency.
* :func:`run_jobs` runs many jobs concurrently, validates each completion (e.g. with
  :class:`ResponseValidator`), makes at most one repair round per attempt, and appends
  one record per job to a JSONL file. Re-running with ``resume=True`` skips jobs that
  already have a successful record, so a job killed by the wall-time limit continues.

The runner takes a plain ``send(messages) -> Completion`` callable, so it is testable
without a server.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from . import parse as parse_mod

# --------------------------------------------------------------------------- config / results


@dataclass
class GenerationConfig:
    model: str
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: Optional[int] = 20
    max_tokens: int = 16384
    enable_thinking: bool = True
    seed: Optional[int] = None
    presence_penalty: Optional[float] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)

    def request_kwargs(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
        if self.top_k is not None:
            extra["top_k"] = self.top_k
        extra.update(self.extra_body)
        kw: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "extra_body": extra,
        }
        if self.seed is not None:
            kw["seed"] = self.seed
        if self.presence_penalty is not None:
            kw["presence_penalty"] = self.presence_penalty
        return kw


@dataclass
class Completion:
    text: str
    reasoning: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    model: Optional[str] = None


class VLLMClient:
    """Thin wrapper over ``openai.OpenAI`` pointed at a vLLM server."""

    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: float = 14400.0,
                 max_retries: int = 5, backoff_s: float = 2.0):
        from openai import OpenAI  # imported lazily so tests do not need the package

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    def chat(self, messages: Sequence[Dict[str, str]], cfg: GenerationConfig) -> Completion:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(messages=list(messages), **cfg.request_kwargs())
                choice = resp.choices[0]
                msg = choice.message
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None else {}
                return Completion(text=msg.content or "", reasoning=reasoning, finish_reason=choice.finish_reason,
                                  usage=usage, latency_s=time.time() - t0, model=getattr(resp, "model", None))
            except Exception as exc:  # noqa: BLE001 - retry any transport/API error
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.backoff_s * (2 ** attempt) * (0.5 + random.random()))
        raise RuntimeError(f"chat request failed after {self.max_retries + 1} attempts: {last_exc}") from last_exc

    def sender(self, cfg: GenerationConfig) -> Callable[[Sequence[Dict[str, str]]], Completion]:
        return lambda messages: self.chat(messages, cfg)


def wait_for_server(base_url: str, timeout_s: float = 3600.0, poll_s: float = 15.0) -> bool:
    """Block until ``<base_url>/health`` answers 200 (vLLM), or ``timeout_s`` passes."""
    import urllib.request

    health = base_url.rstrip("/")
    if health.endswith("/v1"):
        health = health[:-3]
    health += "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=10) as r:  # noqa: S310 - local server
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(poll_s)
    return False


# --------------------------------------------------------------------------- validation hook


@dataclass
class Validation:
    ok: bool
    errors: List[str]
    payload: Any = None   # e.g. ParsedResponse


class ResponseValidator:
    """Validator for answer JSON: parse with :func:`twin.parse.parse_response`, build a
    repair message, and merge a repair round. ``job.meta["questions"]`` holds the
    prompt's non-DB question list."""

    def check(self, text: str, job: "Job") -> Validation:
        parsed = parse_mod.parse_response(text, job.meta["questions"])
        return Validation(ok=parsed.ok, errors=[str(e) for e in parsed.errors], payload=parsed)

    def repair_message(self, validation: Validation, job: "Job") -> str:
        return parse_mod.repair_prompt(validation.payload, job.meta["questions"])

    def merge(self, validation: Validation, repaired: Validation) -> Validation:
        merged = parse_mod.merge_repair(validation.payload, repaired.payload)
        return Validation(ok=merged.ok, errors=[str(e) for e in merged.errors], payload=merged)

    @staticmethod
    def answers(validation: Validation) -> Optional[Dict[str, Any]]:
        return validation.payload.answers if validation.payload is not None else None


# --------------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    messages: List[Dict[str, str]]
    meta: Dict[str, Any] = field(default_factory=dict)

    def record_meta(self) -> Dict[str, Any]:
        """Meta without bulky entries (the question dicts) for the JSONL record."""
        return {k: v for k, v in self.meta.items() if k != "questions"}


@dataclass
class RunStats:
    total: int = 0
    skipped: int = 0
    succeeded: int = 0
    failed: int = 0
    repaired: int = 0
    errors: int = 0


def load_jsonl(path: os.PathLike) -> Dict[str, Dict[str, Any]]:
    """id -> last record in the file (later lines win)."""
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a partial last line from an interrupted run
            out[rec["id"]] = rec
    return out


def _cut_off(call: str, attempt: int, text: Optional[str], reasoning: Optional[str],
             usage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {"call": call, "attempt": attempt, "completion_tokens": (usage or {}).get("completion_tokens"),
            "text": text, "reasoning": reasoning}


def cut_off_responses(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every response of a record that hit max_tokens: the ones kept in ``cut_off`` (a retry or
    the repair turn replaced them) plus the last attempt, whose text is in the record itself."""
    out = list(rec.get("cut_off") or [])
    if rec.get("finish_reason") == "length":
        out.append(_cut_off("attempt", rec.get("answered_attempt", rec.get("attempts", 1)), rec.get("text"), rec.get("reasoning"), rec.get("usage")))
    return sorted(out, key=lambda c: (c["attempt"], c["call"] == "repair"))


def _run_one(job: Job, send: Callable[[Sequence[Dict[str, str]]], Completion],
             validator: Optional[Any], max_attempts: int, repair: bool) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"id": job.id, "meta": job.record_meta(), "ok": False, "attempts": 0,
                           "repaired": False, "errors": [], "n_exceptions": 0, "n_truncated": 0, "attempt_tokens": [],
                           "cut_off": [], "ts": time.time()}
    for attempt in range(1, max_attempts + 1):
        rec["attempts"] = attempt
        try:
            comp = send(job.messages)
        except Exception as exc:  # noqa: BLE001
            rec["errors"] = [f"request error: {exc}"]
            rec["n_exceptions"] += 1
            continue
        if rec.get("finish_reason") == "length":     # keep what the new attempt overwrites
            rec["cut_off"].append(_cut_off("attempt", rec["answered_attempt"], rec["text"], rec["reasoning"], rec["usage"]))
        rec["answered_attempt"] = attempt
        rec.update({"text": comp.text, "reasoning": comp.reasoning, "finish_reason": comp.finish_reason,
                    "usage": comp.usage, "latency_s": comp.latency_s, "model": comp.model})
        rec["n_truncated"] += comp.finish_reason == "length"
        rec["attempt_tokens"].append((comp.usage or {}).get("completion_tokens"))
        if validator is None:
            rec["ok"] = True
            return rec
        val = validator.check(comp.text, job)
        if not val.ok and not (comp.text or "").strip() and attempt < max_attempts:
            # thinking used up max_tokens: there is no answer to repair, so sample again
            rec["errors"] = list(val.errors)
            continue
        if not val.ok and repair:
            messages = list(job.messages) + [{"role": "assistant", "content": comp.text},
                                             {"role": "user", "content": validator.repair_message(val, job)}]
            try:
                comp2 = send(messages)
                rec["repair_text"] = comp2.text
                rec["repair_usage"] = comp2.usage
                if comp2.finish_reason == "length":
                    rec["cut_off"].append(_cut_off("repair", attempt, comp2.text, comp2.reasoning, comp2.usage))
                rec["latency_s"] += comp2.latency_s
                val = validator.merge(val, validator.check(comp2.text, job))
                rec["repaired"] = True
            except Exception as exc:  # noqa: BLE001
                rec["errors"] = list(val.errors) + [f"repair request error: {exc}"]
        rec["ok"] = val.ok
        rec["errors"] = list(val.errors)
        ans = getattr(validator, "answers", None)
        if ans is not None:
            rec["answers"] = ans(val)
        if val.ok:
            return rec
    return rec


def run_jobs(jobs: Iterable[Job], out_path: os.PathLike,
             send: Callable[[Sequence[Dict[str, str]]], Completion],
             validator: Optional[Any] = None, workers: int = 4, resume: bool = True,
             max_attempts: int = 2, repair: bool = True,
             progress: Optional[Callable[[Dict[str, Any], RunStats], None]] = None) -> RunStats:
    """Run ``jobs`` through ``send`` with ``workers`` threads, appending one JSONL record
    per job to ``out_path``. With ``resume``, jobs whose last record is ``ok`` are skipped."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {k for k, r in load_jsonl(out_path).items() if r.get("ok")} if resume else set()
    jobs = list(jobs)
    stats = RunStats(total=len(jobs))
    todo = [j for j in jobs if j.id not in done]
    stats.skipped = len(jobs) - len(todo)
    lock = threading.Lock()
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_run_one, j, send, validator, max_attempts, repair): j for j in todo}
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if rec.get("ok"):
                    stats.succeeded += 1
                else:
                    stats.failed += 1
                if rec.get("repaired"):
                    stats.repaired += 1
                if rec.get("n_exceptions"):
                    stats.errors += 1
                if progress is not None:
                    progress(rec, stats)
    return stats


def stats_dict(stats: RunStats) -> Dict[str, int]:
    return asdict(stats)
