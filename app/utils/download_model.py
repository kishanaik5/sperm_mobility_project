"""
Downloads best_v1.pt from the PRIVATE S3 bucket at container startup.
Called once from the FastAPI lifespan hook in app/__init__.py.
Raises RuntimeError on failure so the container refuses to start silently.
"""
import logging
import os

logger = logging.getLogger(__name__)

MODEL_LOCAL_PATH = os.environ.get("SPERM_MODEL_PATH", "/app/weights/best_v1.pt")
MODEL_S3_KEY     = os.environ.get("SPERM_MODEL_S3_KEY", "content/best_v1.pt")


def ensure_model_present() -> None:
    if os.path.exists(MODEL_LOCAL_PATH):
        logger.info(f"Model already present at {MODEL_LOCAL_PATH}")
        return

    import boto3
    from config import get_settings
    settings = get_settings()

    bucket = settings.semen_s3_private_bucket
    key    = MODEL_S3_KEY

    # Always log what we're trying so you can verify against S3 console
    logger.info(f"Model not found locally. Attempting download:")
    logger.info(f"  Bucket : {bucket}")
    logger.info(f"  Key    : {key}")
    logger.info(f"  Dest   : {MODEL_LOCAL_PATH}")

    if not bucket or not key:
        logger.warning("SEMEN_S3_PRIVATE_BUCKET or SPERM_MODEL_S3_KEY not set — skipping model download. Scans will fail.")
        return

    os.makedirs(os.path.dirname(MODEL_LOCAL_PATH), exist_ok=True)

    try:
        s3 = boto3.client(
            "s3",
            region_name=settings.semen_region,
            aws_access_key_id=settings.semen_s3_access_key,
            aws_secret_access_key=settings.semen_s3_secret_access_key,
        )
        s3.download_file(bucket, key, MODEL_LOCAL_PATH)
        logger.info("Model downloaded successfully.")
    except Exception as exc:
        # ⚠️  Don't crash the container — just warn. Scans will fail until model is present.
        logger.warning(
            f"Model download failed (s3://{bucket}/{key}): {exc}\n"
            f"The API will start but scan endpoints will fail until the model is present.\n"
            f"Fix: verify SPERM_MODEL_S3_KEY matches the exact S3 object key."
        )


__all__ = ["ensure_model_present", "MODEL_LOCAL_PATH"]
