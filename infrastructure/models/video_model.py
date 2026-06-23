import random


class VideoModel:

    def predict(self):

        confidence = round(random.uniform(80, 99), 2)

        label = random.choice([
            "REAL",
            "AI_GENERATED"
        ])

        return label, confidence