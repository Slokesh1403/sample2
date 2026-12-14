import sys
import uuid
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from settings import sett

embedder = TextEmbedding(sett.embedder)


def get_conn():
    client = QdrantClient(
        url=sett.qdrant_url,
        api_key=sett.qdrant_api_key,
    )
    return client


def embed(texts):
    return [v.tolist() for v in embedder.embed(texts)]


def chunk(text: str, max_chars: int = 800) -> list[str]:
    chunks, current = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def ingest(folder):
    qdrant = get_conn()

    if not qdrant.collection_exists(sett.collection_name):
        qdrant.create_collection(
            sett.collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    texts, sources = [], []
    for path in Path(folder).glob("**/*"):
        if path.suffix.lower() in (".txt", ".md"):
            for c in chunk(path.read_text(encoding="utf-8")):
                texts.append(c)
                sources.append(path.name)

    if not texts:
        print(f"No .txt or .md files found in '{folder}'. Nothing to ingest.")
        return
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={"text": t, "source": s},
        )
        for vec, t, s in zip(embed(texts), texts, sources)
    ]
    qdrant.upsert(sett.collection_name, points)


def retrieve(question):
    qdrant = get_conn()
    hits = qdrant.query_points(
        sett.collection_name, query=embed([question])[0], limit=sett.top_k
    ).points
    return [h.payload for h in hits]


def get_resp(question):
    context = "\n\n---\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in retrieve(question)
    )

    model = ChatGoogleGenerativeAI(
        model=sett.model_name,
        api_key=sett.api_key,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using only the provided context. If the context doesn't contain the answer, say you don't know."),
        ("user", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    chain = prompt | model
    result = chain.invoke({"context": context, "question": question})

    content = result.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return str(content)

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""

    if cmd == "ingest" and len(sys.argv) > 2:
        ingest(sys.argv[2])

    elif cmd == "ask" and len(sys.argv) > 2:
        print(get_resp(" ".join(sys.argv[2:])))

    elif cmd == "chat":
        while (q := input("\nYou: ").strip()) not in {"", "exit", "quit"}:
            print("\nGemini:", get_resp(q))


if __name__ == "__main__":
    main()

