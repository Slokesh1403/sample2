import os

from dotenv import load_dotenv

load_dotenv()


class Settings:

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("MODEL_NAME")
    embedder = os.getenv("EMBEDDER", "BAAI/bge-small-en-v1.5")
    collection_name = os.getenv("COLLECTION_NAME", "docs")
    top_k = int(os.getenv("TOP_K", "3"))
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")


sett = Settings()