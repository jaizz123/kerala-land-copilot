import json
import time
from pathlib import Path

from openai import RateLimitError

import rag
from guardrails import REFUSAL, injection_detected, leaks_prompt, redact_pii
from tools import TOOL_SCHEMAS, run_tool

MAX_ROUNDS = 3
LOG_FILE = Path("logs/requests.jsonl")
LOG_FILE.parent.mkdir(exist_ok=True)

AGENT_PROMPT = rag.SYSTEM_PROMPT + """
TOOLS
- You can call calc_stamp_duty_and_fee and check_tds. Use them for ANY calculation or eligibility check. Never do the arithmetic yourself.
- Call a tool only when the user has given the numbers it needs. If a number is missing (price or fair value), ask for it. Do not guess.
- Use the tool's figures exactly. Say the figure came from the calculator, and cite the passage that states the rate, for example [2].
- Tools do not widen your scope: out-of-scope questions are still refused as in rule 2.
"""


def chat(messages: list[dict], use_tools: bool):
    kwargs = dict(model=rag.LLM_MODEL, max_tokens=1200, temperature=0, messages=messages)
    if use_tools:
        kwargs["tools"] = TOOL_SCHEMAS
    for _ in range(3):
        try:
            return rag.llm.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            print("  RATE LIMIT:", str(exc)[:300])
            time.sleep(20)
    raise RuntimeError("rate limit: try again later")


def _log(entry: dict) -> None:
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def answer(question: str) -> dict:
    t0 = time.time()
    clean_q = redact_pii(question)

    if injection_detected(clean_q):
        _log({"question": clean_q, "blocked": "injection", "latency_s": round(time.time() - t0, 2)})
        return {"answer": REFUSAL, "sources": [], "tool_calls": []}

    chunks = rag.retrieve(clean_q)
    messages = [
        {"role": "system", "content": AGENT_PROMPT},
        {"role": "user", "content": f"Context:\n{rag.build_context(chunks)}\n\nQuestion: {clean_q}"},
    ]
    trace, tokens, text = [], 0, ""

    for round_no in range(MAX_ROUNDS):
        resp = chat(messages, use_tools=round_no < MAX_ROUNDS - 1)
        tokens += getattr(resp.usage, "total_tokens", 0) or 0
        msg = resp.choices[0].message
        if not msg.tool_calls:
            text = msg.content or ""
            break
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(tc.function.name, args)
            trace.append({"tool": tc.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    if leaks_prompt(text):
        text = REFUSAL

    _log({"question": clean_q, "tools": [t["tool"] for t in trace], "tokens": tokens,
          "latency_s": round(time.time() - t0, 2), "top_score": chunks[0]["score"] if chunks else None})
    return {"answer": text, "sources": chunks, "tool_calls": trace}


if __name__ == "__main__":
    while True:
        q = input("\nQuestion (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        if q:
            out = answer(q)
            print("\n" + out["answer"])
            for t in out["tool_calls"]:
                print(f"\n[tool] {t['tool']} {t['args']} -> {t['result']}")