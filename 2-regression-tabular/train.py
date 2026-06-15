import argparse

import joblib
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from tabular import TARGET, build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the tabular regression model.")
    p.add_argument("--train", default="data/train.csv", help="path to train.csv")
    p.add_argument("--model-out", default="model.joblib", help="where to save the model")
    p.add_argument("--alpha", type=float, default=1.0, help="ridge regularisation strength")
    p.add_argument("--test-size", type=float, default=0.2, help="validation fraction")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.train)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"Loaded {len(df)} rows, {X.shape[1]} features from {args.train}")

    # check the score on a held-out split first
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )
    model = build_model(alpha=args.alpha).fit(X_tr, y_tr)
    val_rmse = root_mean_squared_error(y_val, model.predict(X_val))
    print(f"Validation RMSE: {val_rmse:.4f}")

    # then refit on everything for the model I actually save
    model = build_model(alpha=args.alpha).fit(X, y)
    joblib.dump(model, args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
