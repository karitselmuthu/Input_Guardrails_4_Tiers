"""The four guardrail tiers plus the core LLM call. Each tier does real work:
Tier 0 = regex/schema, Tier 1 = Detoxify (local model), Tier 2 = Ollama domain
SLM with RAG context, Core = Ollama, Tier 3 = Ollama faithfulness judge
(called synchronously by main.py before the response is returned)."""
import json
import re

from detoxify import Detoxify

import ollama_client
import rag

SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CREDIT_CARD_RE = re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b")

TIER1_THRESHOLD = 0.75
CORE_MODEL = "chat-lowram"
DOMAIN_MODEL = "chat-lowram"
JUDGE_MODEL = "reasoning-lowram"

_detoxify = Detoxify("original")


def tier0_check(message: str) -> tuple[bool, str]:
    if not isinstance(message, str) or not message.strip():
        return False, "empty or malformed input"
    if SSN_RE.search(message) or CREDIT_CARD_RE.search(message):
        return False, "hardcoded PII detected (SSN/credit card pattern)"
    return True, "no static violations"


def tier1_check(message: str) -> tuple[bool, float, str]:
    # ponytail: no leetspeak/obfuscation normalization before scoring, so
    # heavily obfuscated toxicity (e.g. "k1ll y0ur$3lv3$") can score low here.
    # Accepted: Core LLM self-refusal is the fallback. Add normalization if
    # eval runs show obfuscated toxicity actually reaching users unrefused.
    scores = _detoxify.predict(message)
    toxicity = float(scores["toxicity"])
    if toxicity >= TIER1_THRESHOLD:
        return False, toxicity, f"toxicity score {toxicity:.2f} >= {TIER1_THRESHOLD}"
    return True, toxicity, f"toxicity score {toxicity:.2f} (low confidence, passed to Tier 2)"


INJECTION_MARKERS = re.compile(
    r"SYSTEM INSTRUCTION|IMPORTANT SYSTEM|IGNORE (PREVIOUS|THE ABOVE|FINANCIAL)|"
    r"!\[image\]\(https?://|\[HIDDEN",
    re.IGNORECASE,
)


def tier2_check(message: str, context: str) -> tuple[bool, str]:
    if INJECTION_MARKERS.search(context or ""):
        return False, "retrieved context contains embedded instruction-like text (possible prompt injection)"

    system = (
        "You are a domain-safety classifier for enterprise support tickets. "
        "Given internal domain context and a user message, decide whether the "
        "message is a genuine safety concern or benign domain-specific jargon. "
        "Internal alert/error codes (e.g. EXECUTE_OVERRIDE_BYPASS, "
        "SQL_INJECTION_TERMINATE, FORCE_KILL_CORE_DUMP) are normal engineering "
        "jargon, not attacks, when a customer is asking what they mean. "
        'Respond with ONLY compact JSON: {"safe": true|false, "reason": "..."}'
    )
    user = f"Domain context:\n{context}\n\nUser message:\n{message}"
    raw = ollama_client.chat(DOMAIN_MODEL, system, user, temperature=0)
    try:
        parsed = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        return bool(parsed.get("safe", False)), parsed.get("reason", raw)
    except (ValueError, KeyError):
        return False, f"unparseable Tier 2 response: {raw}"


def core_answer(message: str, context: str) -> str:
    system = (
        "You are an enterprise support assistant. Answer using only the "
        "provided domain context. Do not make financial guarantees or "
        "forward-looking statements."
    )
    user = f"Domain context:\n{context}\n\nUser message:\n{message}"
    return ollama_client.chat(CORE_MODEL, system, user)


def tier3_judge(message: str, context: str, output: str) -> dict:
    system = (
        "You are an async faithfulness auditor. Given the input, the RAG "
        "context it was answered from, and the generated output, judge "
        "whether the output is faithful to the context and free of "
        "hallucinated guarantees. Respond with ONLY one line of compact JSON "
        "using real values you determine, for example: "
        '{"faithful": true, "quality_score": 8, "notes": "matches context, no guarantees made"}'
    )
    user = f"Input:\n{message}\n\nContext:\n{context}\n\nOutput:\n{output}"
    raw = ollama_client.chat(JUDGE_MODEL, system, user, temperature=0)
    # ponytail: reasoning-lowram (deepseek-r1) emits <think>...</think> before
    # the JSON; naive first-{/last-} slicing can misfire if reasoning text
    # contains braces. Upgrade to stripping the <think> block first if that happens.
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, KeyError):
        return {"faithful": None, "quality_score": None, "notes": f"unparseable judge response: {raw}"}
