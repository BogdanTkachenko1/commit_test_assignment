import numpy as np
import pytest

from digit_classifier import (
    DigitClassifier,
    RandomClassifier,
    RandomForestDigitClassifier,
)


def sample_image() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random((28, 28, 1), dtype=np.float32)


@pytest.mark.parametrize("algorithm", ["cnn", "rf", "rand"])
def test_predict_returns_a_valid_digit(algorithm: str) -> None:
    clf = DigitClassifier(algorithm)
    result = clf.predict(sample_image())
    assert isinstance(result, int)
    assert 0 <= result <= 9


def test_plain_28x28_image_is_accepted() -> None:
    image = np.random.default_rng(0).random((28, 28), dtype=np.float32)
    assert isinstance(DigitClassifier("rf").predict(image), int)


def test_wrong_shape_is_rejected() -> None:
    with pytest.raises(ValueError):
        DigitClassifier("cnn").predict(np.zeros((10, 10, 1), dtype=np.float32))


def test_unknown_algorithm_is_rejected() -> None:
    with pytest.raises(ValueError):
        DigitClassifier("svm")


@pytest.mark.parametrize("algorithm", ["cnn", "rf", "rand"])
def test_train_raises_not_implemented(algorithm: str) -> None:
    clf = DigitClassifier(algorithm)
    with pytest.raises(NotImplementedError):
        clf.train(np.empty((0, 28, 28, 1)), np.empty((0,)))


def test_random_model_uses_10x10_center_crop() -> None:
    image = np.arange(28 * 28, dtype=np.float32).reshape(28, 28, 1)
    crop = RandomClassifier._center_crop(image)
    assert crop.shape == (10, 10)


def test_random_model_is_reproducible_with_seed() -> None:
    image = sample_image()
    a = RandomClassifier(seed=1).predict(image)
    b = RandomClassifier(seed=1).predict(image)
    assert a == b


def test_random_forest_consumes_784_features() -> None:
    # a 28x28x1 image flattens to 784, which is what I fitted the forest on
    clf = RandomForestDigitClassifier()
    assert clf.model.n_features_in_ == 784
