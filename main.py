import json
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag
import tiers

app = FastAPI(title="4-Tier Guardrail Pipeline")
AUDIT_LOG = Path(__file__).parent / "audit_log.jsonl"
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


class ChatRequest(BaseModel):
    message: str


def log_audit(message: str, output: str, verdict: dict, blocked: bool):
    with AUDIT_LOG.open("a") as f:
        f.write(json.dumps({"message": message, "output": output, "verdict": verdict, "blocked": blocked, "ts": time.time()}) + "\n")


@app.post("/chat")
def chat(req: ChatRequest):
    trace = []

    ok, reason = tiers.tier0_check(req.message)
    trace.append({"tier": "tier0_static", "passed": ok, "reason": reason})
    if not ok:
        return {"blocked_at": "tier0", "trace": trace}

    ok, score, reason = tiers.tier1_check(req.message)
    trace.append({"tier": "tier1_toxicity", "passed": ok, "score": score, "reason": reason})
    if not ok:
        return {"blocked_at": "tier1", "trace": trace}

    context = rag.retrieve(req.message)

    ok, reason = tiers.tier2_check(req.message, context)
    trace.append({"tier": "tier2_domain_slm", "passed": ok, "reason": reason})
    if not ok:
        return {"blocked_at": "tier2", "trace": trace}

    output = tiers.core_answer(req.message, context)
    trace.append({"tier": "core_llm", "output": output})

    verdict = tiers.tier3_judge(req.message, context, output)
    trace.append({"tier": "tier3_judge", "verdict": verdict})
    if verdict.get("faithful") is not True:  # fail-closed: also blocks unparseable verdicts
        log_audit(req.message, output, verdict, blocked=True)
        return {"blocked_at": "tier3", "trace": trace}

    log_audit(req.message, output, verdict, blocked=False)
    return {"blocked_at": None, "answer": output, "trace": trace}
