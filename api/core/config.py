import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    CHROMA_DB_DIR: str = os.path.join(BASE_DIR, "chroma_db")
    DATA_DIR: str = os.path.join(BASE_DIR, "data")
    DB_PATH: str = os.getenv("DB_PATH", os.path.join(BASE_DIR, "omniassist.db"))

    # Security & CORS
    ALLOWED_ORIGINS: str = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
    SUPERVISOR_API_KEY: str = os.getenv("SUPERVISOR_API_KEY", "")
    AUDIT_SIGNING_SECRET: str = os.getenv("AUDIT_SIGNING_SECRET", "")

    # Per-service API Timeouts (seconds)
    VISION_TIMEOUT_SECONDS: float = float(os.getenv("VISION_TIMEOUT_SECONDS", "20.0"))
    ASR_TIMEOUT_SECONDS: float = float(os.getenv("ASR_TIMEOUT_SECONDS", "15.0"))
    RECONCILIATION_TIMEOUT_SECONDS: float = float(os.getenv("RECONCILIATION_TIMEOUT_SECONDS", "15.0"))

    # SMTP Configuration
    SMTP_SERVER: str = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USERNAME: str = os.getenv("SMTP_USERNAME", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
