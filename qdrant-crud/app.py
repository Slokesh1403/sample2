from uuid import uuid4

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from settings import api_key, collection_name, model as model_name, url

client = QdrantClient(url=url, api_key=api_key)
embedder = SentenceTransformer(model_name)

def create_collection():

    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )

        print("Collection created!")


def create_document(text, category):

    vector = embedder.encode(text).tolist()
    document_id = str(uuid4())

    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=document_id,
                vector=vector,
                payload={
                    "text": text,
                    "category": category
                }
            )
        ]
    )

    return document_id


def read_document(document_id):

    result = client.retrieve(
        collection_name=collection_name,
        ids=[document_id],
        with_payload=True
    )

    return [
        {
            "id": str(point.id),
            "payload": point.payload
        }
        for point in result
    ]


def update_document(document_id, new_text, new_category):

    vector = embedder.encode(new_text).tolist()

    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=document_id,
                vector=vector,
                payload={
                    "text": new_text,
                    "category": new_category
                }
            )
        ]
    )
    return document_id


# def delete_document(document_id):

#     client.delete(
#         collection_name=collection_name,
#         points_selector=models.PointIdsList(
#             points=[document_id]
#         )
#     )

#     return "Document deleted successfully"


def search_documents(query):

    vector = embedder.encode(query).tolist()

    results = client.query_points(
        collection_name=collection_name,
        query=vector,
        limit=5,
        with_payload=True
    )

    return [
        {
            "id": str(point.id),
            "score": point.score,
            "payload": point.payload
        }
        for point in results.points
    ]


def main():
    create_collection()
    print("Document ID:", create_document("Python is a programming language", "programming"))
    

    print(read_document("c050effd-6613-4cf0-ba0b-66afe2e2f2d1"))
    
    document_id = update_document(
        "c050effd-6613-4cf0-ba0b-66afe2e2f2d1",
        "java is a high-level programming language",
        "java programming",
    )
    read_document(document_id)
    print("read_document(document_id):", read_document(document_id))

    # print(delete_document("c050effd-6613-4cf0-ba0b-66afe2e2f2d1"))
    print(search_documents("what is java ?"), search_documents("what is python"))
    # pass


if __name__ == "__main__":
    main()