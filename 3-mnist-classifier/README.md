# MNIST Classifier

Three models that classify a handwritten digit, all behind one interface. 

The task is about the OOP structure, not accuracy, so I don't train anything:
every model's `train()` raises `NotImplementedError`, and the models run
untrained. (The random forest needs to be fitted before sklearn lets it
predict, so I fit it once on a bit of random data - just so `predict()` works.)

## How it's put together

`DigitClassificationInterface` is the contract each model implements:

    train(x_train, y_train) -> None      # raises NotImplementedError here
    predict(image) -> int                # 28x28x1 image in, digit 0-9 out

Three classes implement it. They all take the same 28x28x1 image and reshape it
to whatever they need:

- `CnnClassifier` - keeps it as a 28x28x1 tensor (PyTorch).
- `RandomForestDigitClassifier` - flattens it to a 784-long vector (sklearn).
- `RandomClassifier` - takes the 10x10 center crop and returns a random digit.

`DigitClassifier` is the thing we need to use. We give it the algorithm name
("cnn", "rf" or "rand"), it builds the matching model and forwards
`train()`/`predict()` to it, so the inputs and outputs are identical whichever
model is chosen.

To add a model I'd write one more class implementing the interface and register
it in `classifier.py`.

## Using it

    from digit_classifier import DigitClassifier
    import numpy as np

    image = np.random.rand(28, 28, 1).astype("float32")

    DigitClassifier("cnn").predict(image)    # -> int in 0..9
    DigitClassifier("rf").predict(image)     # -> int in 0..9
    DigitClassifier("rand").predict(image)   # -> int in 0..9

A plain 28x28 array works too - the channel axis gets added for you.

## Setup and tests

Use the shared environment from the top-level README (it has PyTorch and
scikit-learn), then:

    conda activate commit-assignments
    pytest
