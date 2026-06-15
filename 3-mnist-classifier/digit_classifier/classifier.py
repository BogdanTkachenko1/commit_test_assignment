import numpy as np

from .cnn import CnnClassifier
from .interface import DigitClassificationInterface
from .random_forest import RandomForestDigitClassifier
from .random_model import RandomClassifier

_MODELS: dict[str, type[DigitClassificationInterface]] = {
    "cnn": CnnClassifier,
    "rf": RandomForestDigitClassifier,
    "rand": RandomClassifier,
}


class DigitClassifier:
    """Pick a model by name and expose one predict().

    Whichever algorithm I choose ("cnn", "rf" or "rand"), predict() takes a
    28x28x1 image and returns a digit, so callers don't care which model is
    behind it.
    """

    def __init__(self, algorithm: str) -> None:
        if algorithm not in _MODELS:
            raise ValueError(
                f"unknown algorithm {algorithm!r}; choose from {sorted(_MODELS)}"
            )
        self.algorithm = algorithm
        self.model: DigitClassificationInterface = _MODELS[algorithm]()

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.train(x_train, y_train)

    def predict(self, image: np.ndarray) -> int:
        return self.model.predict(image)
