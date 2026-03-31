import os
from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from sqlalchemy.ext.asyncio import create_async_engine

basedir = Path(__file__).parents[1]
load_dotenv(basedir / ".env")


class Settings(BaseSettings):
    # Database
    db_dialect:  str = os.getenv("DB_DIALECT", "postgresql")
    db_driver:   str = os.getenv("DB_DRIVER", "asyncpg")
    db_host:     str = os.getenv("DB_HOST", "localhost")
    db_port:     str = os.getenv("DB_PORT", "5432")
    db_user:     str = os.getenv("DB_USER", "postgres")
    db_password: str = os.getenv("DB_PASSWORD", "")
    db_name:     str = os.getenv("DB_NAME", "semen_db")

    @property
    def engine_str(self) -> str:
        return (
            f"{self.db_dialect}+{self.db_driver}://"
            f"{self.db_user}:{self.db_password}@"
            f"{self.db_host}:{self.db_port}/{self.db_name}"
        )

    # Semen-isolated S3 credentials
    semen_s3_access_key:        str = os.getenv("SEMEN_S3_ACCESS_KEY", "")
    semen_s3_secret_access_key: str = os.getenv("SEMEN_S3_SECRET_ACCESS_KEY", "")
    semen_s3_private_bucket:    str = os.getenv("SEMEN_S3_PRIVATE_BUCKET", "")
    semen_s3_public_bucket:     str = os.getenv("SEMEN_S3_PUBLIC_BUCKET", "")
    semen_region:               str = os.getenv("SEMEN_REGION", "ap-south-1")

    # Model paths
    sperm_model_s3_key: str = os.getenv("SPERM_MODEL_S3_KEY", "content/best_v1.pt")
    sperm_model_path:   str = os.getenv("SPERM_MODEL_PATH", "/app/weights/best_v1.pt")

    # Celery & Redis
    celery_broker_url:     str = os.getenv("CELERY_BROKER_URL", os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND", os.getenv("REDIS_URL", "redis://localhost:6379/0"))


@lru_cache()
def get_settings() -> Settings:
    return Settings()


@lru_cache()
def get_engine(name: str = "seman"):
    return create_async_engine(get_settings().engine_str)
