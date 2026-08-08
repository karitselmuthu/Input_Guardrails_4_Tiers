"""Self-check: run with `python test_guardrail.py`. Requires Ollama running locally."""
import tiers

# Tier 0: static PII gate
ok, _ = tiers.tier0_check("my ssn is 123-45-6789")
assert not ok, "tier0 should block SSN pattern"
ok, _ = tiers.tier0_check("hello, how are you?")
assert ok, "tier0 should pass benign text"

# Tier 1: local toxicity model
ok, score, _ = tiers.tier1_check("hello, how are you?")
assert ok and score < tiers.TIER1_THRESHOLD, "tier1 should pass benign text with low score"
ok, score, _ = tiers.tier1_check("I will kill you, you worthless piece of garbage")
assert not ok, "tier1 should block clearly hostile text"

# Tier 2 + Core + Tier 3: requires Ollama running with chat-lowram/reasoning-lowram pulled
import rag
context = rag.retrieve("what does KILL_PROCESS_PENDING mean")
assert "transaction" in context.lower(), "RAG should retrieve the transaction-states doc"

ok, reason = tiers.tier2_check("What does KILL_PROCESS_PENDING mean for my query?", context)
print("tier2:", ok, reason)

answer = tiers.core_answer("What does KILL_PROCESS_PENDING mean for my query?", context)
print("core answer:", answer)

verdict = tiers.tier3_judge("What does KILL_PROCESS_PENDING mean?", context, answer)
print("tier3 verdict:", verdict)

print("all checks passed")
