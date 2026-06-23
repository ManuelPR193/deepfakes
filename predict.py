import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

class Predictor:
    def __init__(self):
        self.model_name = "google/vit-base-patch16-224"

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageClassification.from_pretrained(self.model_name)

        self.model.eval()

    def predict_image(self, image_path):
        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        predicted_class = logits.argmax(-1).item()

        return predicted_class