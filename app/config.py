from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ENABLE_RERANKER: bool = False
    CHROMA_PATH: str = str(BASE_DIR / "storage" / "chroma")
    UPLOAD_PATH: str = str(BASE_DIR / "storage" / "uploads")
    CHUNK_SIZE: int = 2400
    CHUNK_OVERLAP: int = 400
    TOP_K: int = 5
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

settings = Settings()
Path(settings.CHROMA_PATH).mkdir(parents=True, exist_ok=True)
Path(settings.UPLOAD_PATH).mkdir(parents=True, exist_ok=True)
