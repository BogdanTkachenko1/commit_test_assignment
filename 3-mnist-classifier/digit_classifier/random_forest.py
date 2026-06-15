import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .interface import DigitClassificationInterface, as_image


class RandomForestDigitClassifier(DigitClassificationInterface):
    """Random forest. I flatten the image into a 784-long vector for it.

    Training the real thing is out of scope, but sklearn won't let me call
    predict on an unfitted forest, so I fit it once on a bit of random data -
    just enough that predict() runs and returns a valid digit.
    """

    def __init__(self) -> None:
        self.model = RandomForestClassifier(n_estimators=10, random_state=0)
        rng = np.random.default_rng(0)
        dummy_x = rng.random((50, 784), dtype=np.float32)
        dummy_y = rng.integers(0, 10, size=50)
        self.model.fit(dummy_x, dummy_y)

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        raise NotImplementedError("training is out of scope for this assignment")

    def predict(self, image: np.ndarray) -> int:
        image = as_image(image)
        x = image.reshape(1, -1)  # 1x784
        return int(self.model.predict(x)[0])
