import csv
import json
import re
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
CHUNKS_DIR = Path("data/chunks")
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

SECTION_RE = re.compile(r"^(\d+[A-Z]*)\.\s+\S", re.MULTILINE)


def load_sources() -> dict:
    """Read sources.csv into {file_name: row}."""
    with open("sources.csv", encoding="utf-8", newline="") as f:
        return {row["file_name"]: row for row in csv.DictReader(f)}


def clean(text: str) -> str:
    text = re.sub(r"Compilation note \(read first\)\..*?legal advice\.", "", text,
                  flags=re.DOTALL | re.IGNORECASE)
    # editorial amendment notes such as [Substituted 'two years' by Act No. 41 of 2017 ...]
    text = re.sub(r"\[(?:Substituted|Inserted|Omitted)[^\]]*\]", "", text)
    # India Code footnote lines ("1. Subs. by Act 20 of 1929...") and page footers
    text = re.sub(r"(?m)^\s*\d+\.\s*(?:Subs\.|Ins\.|Added|Omitted|Rep\.|The words?|See )[^\n]*$", "", text)
    text = re.sub(r"(?m)^\s*IndiaCode\s*$", "", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fixed_chunks(pages: list[dict], size: int = 1000, overlap: int = 200) -> list[dict]:
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                cut = text.rfind(" ", start + size - 150, end) 
                if cut != -1:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": p["page"], "section": None, "text": piece})
            if end >= len(text):
                break
            space = text.find(" ", end - overlap, end)          
            start = space + 1 if space != -1 else end
    return chunks


def section_chunks(pages: list[dict]) -> list[dict]:
    
    full = ""
    page_starts = []
    for p in pages:
        page_starts.append((len(full), p["page"]))
        full += p["text"] + "\n"

    def page_at(pos: int) -> int:
        page = page_starts[0][1]
        for start, pg in page_starts:
            if start <= pos:
                page = pg
            else:
                break
        return page

    matches = list(SECTION_RE.finditer(full))
    chunks = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full)
        text = full[m.start():end].strip()
        if text:
            chunks.append({"page": page_at(m.start()), "section": m.group(1), "text": text})
    return chunks


def add_metadata(chunks: list[dict], stem: str, strategy: str, src: dict) -> list[dict]:
    out = []
    for n, c in enumerate(chunks, start=1):
        out.append({
            "chunk_id": f"{stem}-{strategy}-{n}",
            "strategy": strategy,
            "file_name": src.get("file_name", stem + ".pdf"),
            "title": src.get("title", stem),
            "source_url": src.get("source_url", "unknown"),
            "effective_date": src.get("effective_date", "unknown"),
            **c,
        })
    return out


def save(chunks: list[dict], stem: str, strategy: str) -> None:
    path = CHUNKS_DIR / f"{stem}_{strategy}.json"
    path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    if chunks:
        avg = sum(len(c["text"]) for c in chunks) // len(chunks)
        longest = max(len(c["text"]) for c in chunks)
        print(f"  {strategy}: {len(chunks)} chunks, average {avg} chars, longest {longest}")
    else:
        print(f"  {strategy}: no chunks")
def merge_short(chunks: list[dict], min_chars: int = 300) -> list[dict]:
    """Merge very short chunks (usually list items) into the next chunk."""
    merged = []
    carry = None
    for c in chunks:
        if carry:
            c = {**c, "text": carry["text"] + "\n" + c["text"],
                 "page": carry["page"], "section": carry["section"]}
            carry = None
        if len(c["text"]) < min_chars:
            carry = c
        else:
            merged.append(c)
    if carry:
        merged.append(carry)
    return merged


def main() -> None:
    sources = load_sources()
    for path in sorted(PROCESSED_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        pages = [{"page": p["page"], "text": clean(p["text"])} for p in data["pages"]]
        src = sources.get(data["file_name"], {})
        if not src:
            print(f"WARNING: {data['file_name']} not found in sources.csv")
        print(data["file_name"])

        fixed = fixed_chunks(pages)
        save(add_metadata(fixed, path.stem, "fixed", src), path.stem, "fixed")

        sec = merge_short(section_chunks(pages))
        if len(sec) >= 3:
            save(add_metadata(sec, path.stem, "section", src), path.stem, "section")
            best, label = sec, "section"
        else:
            print("  section: skipped (no numbered sections found)")
            best, label = fixed, "fixed"
        save(add_metadata(best, path.stem, "auto", src), path.stem, "auto")
        print(f"  auto: uses {label} chunks")


if __name__ == "__main__":
    main()