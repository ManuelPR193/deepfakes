from domain.entities.prediction import Prediction
from domain.repositories.detector_repository import DetectorRepository
from infrastructure.models.video_model import VideoModel


class PyTorchDetectorRepository(DetectorRepository):

    def __init__(self):
        self.model = VideoModel()

    def predict(self, video_path: str):

        label, confidence = self.model.predict()

        return Prediction(
            label=label,
            confidence=confidence
        )