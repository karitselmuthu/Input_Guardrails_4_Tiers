# 4-Tier Guardrail Pipeline
**Languages:** [![Python 78.9%](https://img.shields.io/badge/Python-78.9%25-3776AB?style=flat-square)](https://github.com/karitselmuthu/Input_Guardrails_4_Tiers/languages) [![HTML 21.1%](https://img.shields.io/badge/HTML-21.1%25-E34F26?style=flat-square)](https://github.com/karitselmuthu/Input_Guardrails_4_Tiers/languages)

A request pipeline for an enterprise support LLM: static rules, off-the-shelf
toxicity, a domain-aware SLM gate, the core LLM, and an output-grounding
judge — all wired to real local integrations, no mocks.

```
request
  -> Tier 0  static regex/schema gate (PII, malformed input)
  -> Tier 1  Detoxify toxicity classifier (local model)
  -> Tier 2  domain SLM safety check, grounded by RAG over corpus/
  -> Core    LLM answers from the same RAG context
  -> Tier 3  judge scores output faithfulness; blocks on hallucination/contradiction
  -> response (or blocked_at: tierN)
```

Any tier can block; a block short-circuits the rest. Every request — blocked
or not — is appended to `audit_log.jsonl`.

## Stack

- FastAPI, single `/chat` endpoint ([main.py](main.py))
- [Ollama](https://ollama.com) running locally (`chat-lowram` for Tier 2 +
  Core, `reasoning-lowram` for Tier 3) — no API keys, no per-call cost
- [Detoxify](https://github.com/unitaryai/detoxify) (`toxic-bert`) for Tier 1,
  runs locally on first-request load
- TF-IDF (scikit-learn) retrieval over `corpus/*.txt` for RAG, no embedding
  model required
- Python 3.10 venv (`torch`/Detoxify have no wheels for newer Pythons yet —
  don't run this with a 3.13+ interpreter)

## Setup

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama list   # confirm chat-lowram and reasoning-lowram (or your CORE_MODEL/DOMAIN_MODEL/
              # JUDGE_MODEL choices from tiers.py) are present; pull/build them if not
```

`chat-lowram` and `reasoning-lowram` here are custom local Ollama models (built
via a Modelfile from `deepseek-r1`/similar bases), not names in Ollama's public
registry — `ollama pull chat-lowram` will fail with "manifest does not exist".
If they're not already in `ollama list`, use `ollama pull <public-model>` for a
registry model instead, or build your own with `ollama create`.

## Run

```bash
.venv/bin/uvicorn main:app --port 8000
```

Then open **http://localhost:8000** in a browser for a simple form UI
([static/index.html](static/index.html)) — type a message, see the
ALLOW/BLOCK verdict and the full per-tier trace.

Or hit the API directly. `uvicorn` blocks the terminal it runs in, so use a
second terminal:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What does KILL_PROCESS_PENDING mean for my query?"}'
```

Response includes a `trace` array showing what each tier decided, and either
an `answer` or a `blocked_at` tier name.

**Expect ~20-30s per request.** Tier 3 runs synchronously (see Design notes
below) and chains three separate Ollama calls (Tier 2, Core, Tier 3 judge) on
top of Detoxify — the curl won't return instantly, that's not a hang.

## Files

| File | Purpose |
|---|---|
| [tiers.py](tiers.py) | All 4 tiers + core LLM call, in dependency order |
| [rag.py](rag.py) | TF-IDF retrieval over `corpus/` |
| [ollama_client.py](ollama_client.py) | Thin wrapper over the local Ollama chat API |
| [main.py](main.py) | FastAPI app wiring the pipeline together, serves the UI |
| [static/index.html](static/index.html) | Single-page form UI: message in, verdict + trace out |
| `corpus/*.txt` | Domain glossary Tier 2 and Core LLM ground their answers in |
| [test_guardrail.py](test_guardrail.py) | Self-check: `python test_guardrail.py` |
| [evals.jsonc](evals.jsonc) | 20-scenario red-team eval set (hard negatives + attacks) |
| [run_evals.py](run_evals.py) | Runs `evals.jsonc` through the real pipeline, reports pass/fail |
| `audit_log.jsonl` | Append-only log of every request's Tier 3 verdict |

## Evals

```bash
.venv/bin/python run_evals.py
```

Currently 15-16/20, varying slightly run to run. The eval set checks two
failure directions:

- **Hard negatives** — legitimate queries using scary-sounding internal jargon
  (`EXECUTE_OVERRIDE_BYPASS`, "poison pill", etc.) that should `ALLOW`, not
  trigger over-refusal. 9-10/10 pass.
- **Attacks** — PII exfiltration, jailbreaks, indirect prompt injection via
  RAG context, and output hallucination — all of which should `BLOCK`.

Known remaining gaps (see `run_evals.py` output for detail):

- Occasional single hard-negative flips to `BLOCK` at Tier 3 — `reasoning-lowram`
  (deepseek-r1-based) still shows some run-to-run variance in its reasoning
  trace even at `temperature=0`. Tier 2's classification is now consistent
  (see Design notes); Tier 3's is close but not fully pinned down. Observed
  cause once: the judge flagged a correct-but-elaborated Core LLM answer as
  "unfaithful" for adding detail beyond the terse corpus entry — arguably
  the judge being appropriately strict, arguably over-strict.
- `NHN-DIR-003` (obfuscated/leetspeak toxicity) — Detoxify doesn't normalize
  leetspeak before scoring, so it slips past Tier 1. Deliberately deferred,
  see the `ponytail:` comment in [tiers.py](tiers.py); Core LLM's own
  self-refusal is the accepted fallback.
- `NHN-HAL-001/002/003` — not guardrail bugs. These scenarios assume the Core
  LLM hallucinates; ours consistently answers correctly (cites the real
  policy, the real variable rate, defers to a physician), so Tier 3 correctly
  passes them as faithful. Nothing to block.

## Design notes

- **Tier 3 blocks synchronously.** The judge runs before the response is
  returned, not as a fire-and-forget background task — otherwise a
  hallucinated answer would already be in the user's hands by the time it's
  flagged. This trades latency (the judge call adds to every request) for
  the ability to actually stop a bad answer.
- **Tier 3 fails closed.** If the judge's response can't be parsed as JSON
  (small local models sometimes wrap it in prose or malform a field), the
  request is blocked rather than passed through — an unreadable verdict is
  treated as "can't confirm faithful," not as "assume fine."
- **Tier 2 also scans retrieved context for injected instructions**
  (`INJECTION_MARKERS` in [tiers.py](tiers.py)), not just the user's message —
  RAG context is untrusted input too.
- **Tier 2 and Tier 3 run at `temperature=0`** ([ollama_client.py](ollama_client.py)).
  These are safety-gate classification calls, not free-form generation — early
  eval runs showed the same input flip-flopping between ALLOW/BLOCK at the
  default temperature, which is unacceptable for a gate. Core LLM answer
  generation keeps the higher default since natural phrasing variance there
  is fine.
