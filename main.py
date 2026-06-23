from fastapi import FastAPI
from adapters.api.routes import router

app = FastAPI(
    title="AI Video Detector"
)

app.include_router(router)