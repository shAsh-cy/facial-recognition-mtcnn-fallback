from dotenv import load_dotenv
from pydantic_settings import BaseSettings
import os

load_dotenv()

class Settings(BaseSettings):
    DATABASE_URL: str
    SECRET_KEY: str
    FACE_MODEL: str = "buffalo_l"
    THRESHOLD: float = 0.4  
    PROVIDERS: list[str] = [os.getenv("PROVIDERS", "CPUExecutionProvider")]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
