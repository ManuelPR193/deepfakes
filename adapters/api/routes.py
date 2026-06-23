import os
from fastapi import APIRouter, UploadFile, File

from application.use_cases.detect_video_use_case import DetectVideoUseCase
from infrastructure.repositories.pytorch_detector_repository import (
    PyTorchDetectorRepository
)

router = APIRouter()


@router.post("/detect")

async def detect_video(file: UploadFile = File(...)):

    os.makedirs("uploads", exist_ok=True)

    path = f"uploads/{file.filename}"

    with open(path, "wb") as buffer:
        buffer.write(await file.read())

    repository = PyTorchDetectorRepository()

    use_case = DetectVideoUseCase(repository)

    result = use_case.execute(path)

    return {
        "prediction": result.label,
        "confidence": result.confidence
    }