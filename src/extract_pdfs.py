import json
from pathlib import Path

import fitz  # this is PyMuPDF

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Return one dict per page: {"page": 1, "text": "..."}"""
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append({"page": i, "text": page.get_text()})
    return pages


def main() -> None:
    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        pages = extract_pdf(pdf_path)
        total_chars = sum(len(p["text"]) for p in pages)
        empty_pages = sum(1 for p in pages if len(p["text"].strip()) < 50)

        out_path = OUT_DIR / (pdf_path.stem + ".json")
        out_path.write_text(
            json.dumps({"file_name": pdf_path.name, "pages": pages}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{pdf_path.name}: {len(pages)} pages, {total_chars} characters, {empty_pages} near-empty pages")


if __name__ == "__main__":
    main()