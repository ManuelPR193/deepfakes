class DetectVideoUseCase:

    def __init__(self, detector_repository):
        self.detector_repository = detector_repository

    def execute(self, video_path: str):

        return self.detector_repository.predict(video_path)