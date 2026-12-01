"""Train the census salary classifier, save it and report slice metrics.

Run from the project root with ``python -m starter.train_model``.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.config import (
    CAT_FEATURES,
    DATA_PATH,
    ENCODER_PATH,
    LABEL,
    LB_PATH,
    MODEL_PATH,
    SLICE_OUTPUT_PATH,
)
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    save_artifact,
    train_model,
)


def main():
    data = pd.read_csv(DATA_PATH, skipinitialspace=True)

    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label=LABEL,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)
    save_artifact(model, MODEL_PATH)
    save_artifact(encoder, ENCODER_PATH)
    save_artifact(lb, LB_PATH)

    precision, recall, fbeta = compute_model_metrics(
        y_test, inference(model, X_test)
    )
    print(
        f"Test set -> precision: {precision:.4f}, "
        f"recall: {recall:.4f}, F1: {fbeta:.4f}"
    )

    lines = [
        "Model performance on slices of the test set "
        "(each categorical feature held fixed)",
        f"Overall: precision={precision:.4f} recall={recall:.4f} "
        f"fbeta={fbeta:.4f} n={len(test)}",
        "",
    ]
    for feature in CAT_FEATURES:
        slices = compute_slice_metrics(
            model, test, feature, CAT_FEATURES, LABEL, encoder, lb
        )
        lines.append(f"=== {feature} ===")
        for row in slices.itertuples(index=False):
            lines.append(
                f"{feature}={row.value} | n={row.n_samples} | "
                f"precision={row.precision:.4f} | recall={row.recall:.4f} | "
                f"fbeta={row.fbeta:.4f}"
            )
        lines.append("")
    SLICE_OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Slice metrics written to {SLICE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
