import torch.nn as nn
from torchvision.models import efficientnet_b0


class EfficientNetDetector(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = efficientnet_b0(weights="DEFAULT")

        features = self.model.classifier[1].in_features

        self.model.classifier[1] = nn.Linear(
            features,
            2
        )

    def forward(self, x):
        return self.model(x)