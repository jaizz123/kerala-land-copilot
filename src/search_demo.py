from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

model = SentenceTransformer(MODEL_NAME)
client = QdrantClient(path="data/qdrant")


def search(strategy: str, question: str, k: int = 10) -> None:
    vec = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    result = client.query_points(collection_name=f"land_{strategy}", query=vec, limit=k)
    print(f"\n=== {strategy} ===")
    for r in result.points:
        p = r.payload
        print(f"[{r.score:.3f}] {p['title']} | page {p['page']} | section {p['section']}")
        print("   " + p["text"][:300].replace("\n", " "))


while True:
    q = input("\nQuestion (or 'quit'): ").strip()
    if q.lower() == "quit":
        break
    if q:
        search("fixed", q)
        search("section", q)