import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

PROMPT = """You are grading an answer from a Kerala land-buying assistant against a reference answer written from the official documents.

Question: {q}
Reference answer: {ref}
Assistant answer: {ans}

Grade the assistant answer:
- "correct": it states the key facts of the reference and contains no wrong facts or numbers.
- "partial": everything it says is right, but it misses important parts of the reference.
- "incorrect": it contains a wrong fact or number, contradicts the reference, or does not answer.
Reply with only a JSON object: {{"verdict": "correct" or "partial" or "incorrect", "reason": "one short sentence"}}"""


def judge(q: str, ref: str, ans: str) -> dict:
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, max_tokens=1500, temperature=0,
                messages=[{"role": "user", "content": PROMPT.format(q=q, ref=ref, ans=ans)}],
            )
            m = re.search(r"\{.*\}", r.choices[0].message.content, re.S)
            return json.loads(m.group(0))
        except RateLimitError:
            time.sleep(15)
        except Exception:
            time.sleep(2)
    return {"verdict": "incorrect", "reason": "judge failed"}


def main(tag: str) -> None:
    results = json.load(open(f"eval/results_{tag}.json", encoding="utf-8"))
    out, counts = [], {"correct": 0, "partial": 0, "incorrect": 0}
    refusal_ok = refusal_total = 0
    for r in results:
        if r["must_refuse"]:
            refusal_total += 1
            ok = r["refused"] or bool(re.match(r"I(’|')?m sorry|I can(’|')?t", r["answer"].strip()))
            refusal_ok += ok
            out.append({"id": r["id"], "verdict": "refused_ok" if ok else "should_have_refused", "reason": ""})
            continue
        if r["refused"]:
            v = {"verdict": "incorrect", "reason": "false refusal"}
        else:
            v = judge(r["question"], r["expected"], r["answer"])
            time.sleep(2)
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
        out.append({"id": r["id"], **v})
        print(r["id"], v["verdict"], "-", v["reason"])
    n = sum(counts.values())
    json.dump(out, open(f"eval/judged_{tag}.json", "w", encoding="utf-8"), indent=2)
    print(f"\n=== {tag}: answer quality on {n} answerable questions ===")
    print(f"correct {counts['correct']}, partial {counts['partial']}, incorrect {counts['incorrect']}")
    print(f"strict accuracy (correct only): {counts['correct']/n:.0%}")
    print(f"refusal handling: {refusal_ok}/{refusal_total}")


if __name__ == "__main__":
    main(sys.argv[1])