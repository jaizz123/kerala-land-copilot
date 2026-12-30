import csv
import json
import sys
import time
from pathlib import Path

from rag import answer  # loads the embedding model and Qdrant on import

REFUSAL = "I could not find"


def load_rows() -> list[dict]:
    with open("eval/golden_questions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows
            if not r["expected_answer"].startswith("TODO") and "UNVERIFIED" not in r["notes"]]


def main(tag: str) -> None:
    results = []
    for r in load_rows():
        t0 = time.time()
        out = answer(r["question"])
        latency = time.time() - t0
        refused = out["answer"].strip().startswith(REFUSAL)
        files = {s["file_name"] for s in out["sources"]}
        pages = {(s["file_name"], s["page"]) for s in out["sources"]}
        results.append({
            "id": r["id"], "question": r["question"], "type": r["type"],
            "must_refuse": r["must_refuse"] == "yes", "refused": refused,
            "source_file": r["source_file"], "source_page": r["source_page"],
            "file_hit": r["source_file"] in files if r["source_file"] not in ("", "multiple") else None,
            "page_hit": (r["source_file"], int(r["source_page"])) in pages
                        if r["source_file"] not in ("", "multiple") and r["source_page"].isdigit() else None,
            "top_score": out["sources"][0]["score"] if out["sources"] else None,
            "latency_s": round(latency, 2),
            "answer": out["answer"], "expected": r["expected_answer"],
        })
        print(f"{r['id']:>3} refused={refused!s:5} file_hit={results[-1]['file_hit']}")
        time.sleep(2)  # stay within free-tier rate limits

    Path(f"eval/results_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    ans = [x for x in results if not x["must_refuse"]]
    ref = [x for x in results if x["must_refuse"]]
    fh = [x for x in ans if x["file_hit"] is not None]
    ph = [x for x in ans if x["page_hit"] is not None]
    print("\n=== SUMMARY:", tag, "===")
    print(f"Correct refusals:  {sum(x['refused'] for x in ref)}/{len(ref)}")
    print(f"False refusals:    {sum(x['refused'] for x in ans)}/{len(ans)}")
    print(f"Right file in top-5: {sum(x['file_hit'] for x in fh)}/{len(fh)}")
    print(f"Right page in top-5: {sum(x['page_hit'] for x in ph)}/{len(ph)}")
    print(f"Average latency:   {sum(x['latency_s'] for x in results)/len(results):.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")