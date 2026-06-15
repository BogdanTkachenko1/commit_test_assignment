import argparse

import joblib
import pandas as pd

from tabular import load_features


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict targets for a test file.")
    p.add_argument("--model", default="model.joblib", help="path to the trained model")
    p.add_argument("--input", default="data/hidden_test.csv", help="path to the test CSV")
    p.add_argument("--output", default="predictions.csv", help="where to write predictions")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model = joblib.load(args.model)
    X = load_features(args.input)
    predictions = model.predict(X)

    pd.DataFrame({"target": predictions}).to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
