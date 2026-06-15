import numpy as np
import torch
from torch import nn

from .interface import DigitClassificationInterface, as_image


class _Net(nn.Module):
    """Small conv net - two conv/pool blocks, then two dense layers."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CnnClassifier(DigitClassificationInterface):
    """CNN model. I feed the image in as a 28x28x1 tensor.

    I don't train it (training is out of scope), so predict just takes the
    argmax of the 10 outputs the network gives from its random weights.
    """

    def __init__(self) -> None:
        self.model = _Net()
        self.model.eval()

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        raise NotImplementedError("training is out of scope for this assignment")

    def predict(self, image: np.ndarray) -> int:
        image = as_image(image)
        x = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)
        return int(logits.argmax(dim=1).item())
