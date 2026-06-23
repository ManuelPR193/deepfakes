import os
import torch

from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from infrastructure.dataset.video_dataset import (
    VideoDataset
)

from infrastructure.models.transforms import transform
from infrastructure.models.efficientnet_detector import (
    EfficientNetDetector
)

# -----------------------------
# CARGAR IMÁGENES
# -----------------------------

image_paths = []
labels = []

real_path = "dataset/real"
fake_path = "dataset/fake"

for file in os.listdir(real_path):

    image_paths.append(
        os.path.join(real_path, file)
    )

    labels.append(0)

for file in os.listdir(fake_path):

    image_paths.append(
        os.path.join(fake_path, file)
    )

    labels.append(1)

# -----------------------------
# DATASET
# -----------------------------

dataset = VideoDataset(
    image_paths,
    labels,
    transform
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

# -----------------------------
# MODELO
# -----------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

model = EfficientNetDetector()

model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=0.0001
)

# -----------------------------
# ENTRENAMIENTO
# -----------------------------

epochs = 10

for epoch in range(epochs):

    running_loss = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {running_loss:.4f}"
    )

# -----------------------------
# GUARDAR MODELO
# -----------------------------

os.makedirs(
    "models",
    exist_ok=True
)

torch.save(
    model.state_dict(),
    "models/model.pth"
)

print("Modelo guardado correctamente")