import json
import re
from pathlib import Path
from db import get_client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

CHUNKS_DIR = Path("data/chunks")
DB_PATH = "data/qdrant"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_CHARS = 2000  


SENTENCE_RE = re.compile(r"(?<=[.;?])\s+") 


def hard_cut(text: str, size: int) -> list[str]:
    """Last resort for one huge sentence: cut at whole words."""
    pieces = []
    while len(text) > size:
        cut = text.rfind(" ", 0, size)
        if cut <= 0:
            cut = size
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def split_long(chunk: dict, size: int = 1500, overlap: int = 200) -> list[dict]:
    """Split a long chunk at sentence boundaries, keeping the same metadata."""
    text = chunk["text"]
    if len(text) <= MAX_CHARS:
        return [chunk]

    units = []
    for sentence in SENTENCE_RE.split(text):
        units.extend(hard_cut(sentence, size) if len(sentence) > size else [sentence])

    parts, current, length = [], [], 0
    for u in units:
        if current and length + len(u) + 1 > size:
            parts.append(" ".join(current))
            # start the next part with the last sentence(s) as overlap
            carry, carry_len = [], 0
            for prev in reversed(current):
                if carry_len + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            current, length = carry, carry_len
        current.append(u)
        length += len(u) + 1
    if current:
        parts.append(" ".join(current))

    return [
        {**chunk, "chunk_id": f"{chunk['chunk_id']}-p{n}", "text": t}
        for n, t in enumerate(parts, start=1)
    ]


def load_chunks(strategy: str) -> list[dict]:
    chunks = []
    for path in sorted(CHUNKS_DIR.glob(f"*_{strategy}.json")):
        for c in json.loads(path.read_text(encoding="utf-8")):
            chunks.extend(split_long(c))
    return chunks


def index(client: QdrantClient, model: SentenceTransformer, strategy: str) -> None:
    chunks = load_chunks(strategy)
    name = f"land_{strategy}"
    print(f"{strategy}: embedding {len(chunks)} chunks...")

    vectors = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(id=i, vector=v.tolist(), payload=c)
        for i, (v, c) in enumerate(zip(vectors, chunks))
    ]
    for i in range(0, len(points), 256):
        client.upsert(collection_name=name, points=points[i:i + 256])
    print(f"{strategy}: stored {len(points)} points in collection '{name}'")


def main() -> None:
    model = SentenceTransformer(MODEL_NAME)
    client = get_client()
    for strategy in ("auto",):
        index(client, model, strategy)


if __name__ == "__main__":
    main()