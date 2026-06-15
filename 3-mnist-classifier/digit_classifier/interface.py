from abc import ABC, abstractmethod

import numpy as np


class DigitClassificationInterface(ABC):
    """The interface every model implements.

    I want all three models to look the same from outside: feed in a 28x28x1
    image, get back one digit (0-9). Each model reshapes that image into
    whatever it actually needs (a tensor, a flat vector, a crop) inside its own
    predict(). A new model just has to implement these two methods.
    """

    @abstractmethod
    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        ...

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        ...


def as_image(image: np.ndarray) -> np.ndarray:
    """Check the input and return it as a 28x28x1 float array.

    I also accept a plain 28x28 array and add the channel axis myself.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.shape == (28, 28):
        array = array[:, :, np.newaxis]
    if array.shape != (28, 28, 1):
        raise ValueError(f"expected a 28x28x1 image, got shape {array.shape}")
    return array
