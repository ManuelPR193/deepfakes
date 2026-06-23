from abc import ABC, abstractmethod


class DetectorRepository(ABC):

    @abstractmethod
    def predict(self, video_path: str):
        pass