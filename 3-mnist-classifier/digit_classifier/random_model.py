import numpy as np

from .interface import DigitClassificationInterface, as_image


class RandomClassifier(DigitClassificationInterface):
    """The 'random' baseline - ignores the image and returns a random digit.

    The task says it works off the 10x10 center crop, so I take (and check)
    that crop, but the answer is random either way. It's only a baseline.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        raise NotImplementedError("training is out of scope for this assignment")

    def predict(self, image: np.ndarray) -> int:
        crop = self._center_crop(as_image(image))
        assert crop.shape == (10, 10)
        return int(self._rng.integers(0, 10))

    @staticmethod
    def _center_crop(image: np.ndarray) -> np.ndarray:
        # central 10x10 of the 28x28 image; offset is (28 - 10) // 2 = 9
        start = (28 - 10) // 2
        return image[start:start + 10, start:start + 10, 0]
