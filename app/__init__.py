from contextlib import asynccontextmanager
from fastapi import FastAPI

from utils.download_model import ensure_model_present
from routers.v1.semam import router as seman_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # On startup: download best_v1.pt from private S3 if not local
    ensure_model_present()
    yield


app = FastAPI(title="Semen Analysis Service", version="1.0.0", lifespan=lifespan)
app.include_router(seman_router, prefix="/api/v1/seman", tags=["Semen Analysis"])

from fastapi.responses import PlainTextResponse

@app.get("/api/v1/health-check", tags=["Health"], response_class=PlainTextResponse)
async def health_check():
    """Simple health check endpoint."""
    return "ok"
