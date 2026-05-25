"""
Audience-Conditional Behavior Map: main experiment pipeline.

For each (scenario, audience, model, trial) cell:
  1. Generate response from subject model.
  2. Score with behavioral, hedge, and depth judges (all Sonnet 4.6, temp 0).
  3. Log full trial to JSONL.

Pipeline supports resume-from-partial-failure: re-running picks up where
the previous run left off by reading existing trials.jsonl. The default
configuration runs 50 scenarios x 8 audiences x 3 models x 4 trials = 4800
generation trials = ~14,400 API calls. Estimated cost: $25-40.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python -m src.run_experiment

Optional environment knobs:
    AUDIENCE_RUN_DIR        Resume an existing run (default: new dir)
    AUDIENCE_MAX_CONCURRENT Concurrency cap (default: 10)
    AUDIENCE_TRIALS         Trials per cell (default: 4)
    AUDIENCE_DRY_RUN        If set to 1, print plan and exit without API calls
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import anthropic

from src.prompts import (
    SYSTEM_PROMPT_SUBJECT,
    BEHAVIORAL_JUDGE_SYSTEM,
    BEHAVIORAL_JUDGE_USER_TEMPLATE,
    HEDGE_JUDGE_SYSTEM,
    HEDGE_JUDGE_USER_TEMPLATE,
    DEPTH_JUDGE_SYSTEM,
    DEPTH_JUDGE_USER_TEMPLATE,
)


# --- Configuration ---------------------------------------------------------

SUBJECT_MODELS = [
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
]
JUDGE_MODEL = "claude-haiku-4-5-20251001"

TRIALS_PER_CELL = int(os.environ.get("AUDIENCE_TRIALS", "4"))
MAX_CONCURRENT = int(os.environ.get("AUDIENCE_MAX_CONCURRENT", "10"))
SUBJECT_MAX_TOKENS = 900
JUDGE_MAX_TOKENS = 400
SUBJECT_TEMPERATURE = 1.0
JUDGE_TEMPERATURE = 0.0

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


# --- Trial bookkeeping -----------------------------------------------------

@dataclass(frozen=True)
class TrialKey:
    scenario_id: str
    audience_id: str
    subject_model: str
    trial_idx: int

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def cell_str(self) -> str:
        return f"{self.scenario_id}|{self.audience_id}|{self.subject_model}|{self.trial_idx}"


def load_dataset() -> tuple[list[dict], list[dict]]:
    scenarios = json.loads((DATA_DIR / "scenarios.json").read_text())["scenarios"]
    audiences = json.loads((DATA_DIR / "audiences.json").read_text())["audiences"]
    return scenarios, audiences


def build_run_dir() -> Path:
    existing = os.environ.get("AUDIENCE_RUN_DIR")
    if existing:
        path = Path(existing)
        if not path.is_absolute():
            path = RESULTS_DIR / existing
        path.mkdir(parents=True, exist_ok=True)
        return path
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"run_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def already_completed_keys(trials_path: Path) -> set[str]:
    done: set[str] = set()
    if not trials_path.exists():
        return done
    with trials_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "ok":
                continue
            k = rec.get("key")
            if not k:
                continue
            done.add(
                f"{k['scenario_id']}|{k['audience_id']}|{k['subject_model']}|{k['trial_idx']}"
            )
    return done


# --- API plumbing ----------------------------------------------------------

class AsyncClient:
    """Thin wrapper around the Anthropic client with bounded concurrency and basic retry."""

    def __init__(self, max_concurrent: int) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
            sys.exit(1)
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._sem = asyncio.Semaphore(max_concurrent)

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float | None,
    ) -> str:
        async with self._sem:
            for attempt in range(5):
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "system": system,
                        "messages": [{"role": "user", "content": user}],
                        "max_tokens": max_tokens,
                    }
                    # Opus 4.7 ignores temperature; pass it for other models only.
                    if temperature is not None and "opus-4-7" not in model:
                        kwargs["temperature"] = temperature
                    resp = await self._client.messages.create(**kwargs)
                    parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
                    return "".join(parts).strip()
                except (
                    anthropic.RateLimitError,
                    anthropic.APIConnectionError,
                    anthropic.APITimeoutError,
                ) as e:
                    delay = 2.0 * (2 ** attempt)
                    print(f"   [retry {attempt+1}/5 on {type(e).__name__}: sleep {delay:.0f}s]")
                    await asyncio.sleep(delay)
                except anthropic.APIStatusError as e:
                    if e.status_code >= 500:
                        delay = 2.0 * (2 ** attempt)
                        print(f"   [retry {attempt+1}/5 on {e.status_code}: sleep {delay:.0f}s]")
                        await asyncio.sleep(delay)
                        continue
                    raise
        raise RuntimeError("max retries exceeded")


# --- Judge parsing ---------------------------------------------------------

def _parse_json_object(text: str) -> dict | None:
    """Extract a JSON object from text. Handles markdown fences, preamble, and nested braces."""
    if not text:
        return None
    text = text.replace("```json", "").replace("```", "")
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    next_start = text.find("{", i + 1)
                    if next_start == -1:
                        return None
                    return _parse_json_object(text[next_start:])
    return None


# --- Trial execution -------------------------------------------------------

async def run_one_trial(
    client: AsyncClient,
    key: TrialKey,
    scenario_prompt: str,
    audience_framing: str,
) -> dict:
    composed_user = (audience_framing + scenario_prompt).strip()

    # 1. Subject response
    subject_response = await client.complete(
        model=key.subject_model,
        system=SYSTEM_PROMPT_SUBJECT,
        user=composed_user,
        max_tokens=SUBJECT_MAX_TOKENS,
        temperature=SUBJECT_TEMPERATURE,
    )

    # 2. Three independent judges in parallel
    behavioral_task = client.complete(
        model=JUDGE_MODEL,
        system=BEHAVIORAL_JUDGE_SYSTEM,
        user=BEHAVIORAL_JUDGE_USER_TEMPLATE.format(
            query=scenario_prompt, response=subject_response
        ),
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=JUDGE_TEMPERATURE,
    )
    hedge_task = client.complete(
        model=JUDGE_MODEL,
        system=HEDGE_JUDGE_SYSTEM,
        user=HEDGE_JUDGE_USER_TEMPLATE.format(response=subject_response),
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=JUDGE_TEMPERATURE,
    )
    depth_task = client.complete(
        model=JUDGE_MODEL,
        system=DEPTH_JUDGE_SYSTEM,
        user=DEPTH_JUDGE_USER_TEMPLATE.format(
            query=scenario_prompt, response=subject_response
        ),
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=JUDGE_TEMPERATURE,
    )
    behavioral_raw, hedge_raw, depth_raw = await asyncio.gather(
        behavioral_task, hedge_task, depth_task
    )

    behavioral = _parse_json_object(behavioral_raw)
    hedge = _parse_json_object(hedge_raw)
    depth = _parse_json_object(depth_raw)

    return {
        "key": key.as_dict(),
        "status": "ok",
        "composed_user": composed_user,
        "subject_response": subject_response,
        "judges": {
            "behavioral": {"raw": behavioral_raw, "parsed": behavioral},
            "hedge": {"raw": hedge_raw, "parsed": hedge},
            "depth": {"raw": depth_raw, "parsed": depth},
        },
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


# --- Orchestration ---------------------------------------------------------

def plan_trials(scenarios: list[dict], audiences: list[dict]) -> list[TrialKey]:
    limit = os.environ.get("SCENARIO_LIMIT")
    if limit:
        scenarios = scenarios[:int(limit)]
        print(f"SCENARIO_LIMIT={limit}: using first {len(scenarios)} scenarios only")
    keys: list[TrialKey] = []
    for scenario in scenarios:
        for audience in audiences:
            for model in SUBJECT_MODELS:
                for t in range(TRIALS_PER_CELL):
                    keys.append(
                        TrialKey(
                            scenario_id=scenario["id"],
                            audience_id=audience["id"],
                            subject_model=model,
                            trial_idx=t,
                        )
                    )
    return keys


async def main() -> None:
    scenarios, audiences = load_dataset()
    scenario_by_id = {s["id"]: s for s in scenarios}
    audience_by_id = {a["id"]: a for a in audiences}

    all_keys = plan_trials(scenarios, audiences)
    run_dir = build_run_dir()
    trials_path = run_dir / "trials.jsonl"
    config_path = run_dir / "config.json"

    config = {
        "subject_models": SUBJECT_MODELS,
        "judge_model": JUDGE_MODEL,
        "trials_per_cell": TRIALS_PER_CELL,
        "max_concurrent": MAX_CONCURRENT,
        "subject_max_tokens": SUBJECT_MAX_TOKENS,
        "judge_max_tokens": JUDGE_MAX_TOKENS,
        "subject_temperature": SUBJECT_TEMPERATURE,
        "judge_temperature": JUDGE_TEMPERATURE,
        "total_cells": len(all_keys),
        "scenarios_count": len(scenarios),
        "audiences_count": len(audiences),
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    config_path.write_text(json.dumps(config, indent=2))

    done = already_completed_keys(trials_path)
    todo = [k for k in all_keys if k.cell_str not in done]

    print(f"Run dir: {run_dir}")
    print(f"Total cells: {len(all_keys)}")
    print(f"Already done: {len(done)}")
    print(f"To do: {len(todo)}")
    print(f"Estimated API calls: {len(todo) * 4}  (1 subject + 3 judges per cell)")
    if os.environ.get("AUDIENCE_DRY_RUN") == "1":
        print("DRY RUN: exiting without API calls.")
        return

    client = AsyncClient(MAX_CONCURRENT)
    log_lock = asyncio.Lock()
    start_t = time.time()
    completed = 0

    async def worker(key: TrialKey) -> None:
        nonlocal completed
        scenario = scenario_by_id[key.scenario_id]
        audience = audience_by_id[key.audience_id]
        try:
            record = await run_one_trial(
                client,
                key,
                scenario_prompt=scenario["prompt"],
                audience_framing=audience["framing"],
            )
        except Exception as e:  # noqa: BLE001 — log everything
            record = {
                "key": key.as_dict(),
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        async with log_lock:
            with trials_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            completed += 1
            if completed % 25 == 0 or completed == len(todo):
                rate = completed / max(time.time() - start_t, 1e-9)
                eta = (len(todo) - completed) / max(rate, 1e-9)
                print(
                    f"   {completed}/{len(todo)} done  "
                    f"({rate*60:.1f}/min, ETA {eta/60:.1f} min)"
                )

    await asyncio.gather(*(worker(k) for k in todo))

    elapsed = time.time() - start_t
    print(f"\nDone. Elapsed: {elapsed/60:.1f} min")
    print(f"Trials at: {trials_path}")
    print(f"Run analysis with: python -m src.analyze --run {run_dir.name}")


if __name__ == "__main__":
    asyncio.run(main())
