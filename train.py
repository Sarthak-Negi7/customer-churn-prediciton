import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent  # works no matter where you run it from
DATA_CANDIDATES = [
    BASE / "data" / "telco_churn.csv",
    BASE / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    Path(r"E:\archive(5)\WA_Fn-UseC_-Telco-Customer-Churn.csv"),
]
MODELS = BASE / "models"
RESULTS = BASE / "results"
CM_DIR = RESULTS / "confusion_matrices"


def find_data():
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        raise FileNotFoundError("CSV not found. Put it at data/telco_churn.csv or next to train.py")
    return path


def main(data_path=None):
    """Train 4 models, compare them, and save the best model + metrics + charts."""
    MODELS.mkdir(exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- load + clean ----------
    data_path = Path(data_path) if data_path else find_data()
    df = pd.read_csv(data_path)
    print("Loaded:", data_path)
    print("Shape:", df.shape)  # expect (7043, 21)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN
    df = df.drop(columns=["customerID"])
    y = (df.pop("Churn") == "Yes").astype(int)
    X = df

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    # ---------- split + train ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "CV F1": round(float(cv_f1), 4),
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred), 4),
            "Recall": round(recall_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
        })
        fitted[name] = pipe
        print(rows[-1])

        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                               display_labels=["No churn", "Churn"]).plot(ax=ax, colorbar=False)
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(CM_DIR / f"{name.replace(' ', '_')}.png", dpi=120)
        plt.close(fig)

    # ---------- compare + save ----------
    metrics = pd.DataFrame(rows)

    ax = metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(
        kind="bar", figsize=(9, 5), rot=15)
    ax.set_title("Model comparison (test set)")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison.png", dpi=120)
    plt.close()

    best = metrics.sort_values("CV F1", ascending=False).iloc[0]["Model"]  # best by CV F1
    joblib.dump(fitted[best], MODELS / "best_model.joblib")
    with open(MODELS / "model_metadata.json", "w") as f:
        json.dump({"best_model": best, "selection_metric": "5-fold CV F1",
                   "train_rows": len(X_train), "test_rows": len(X_test)}, f, indent=2)
    metrics.to_csv(MODELS / "model_metrics.csv", index=False)  # written last = "training finished"
    print("\nBest model:", best)


if __name__ == "__main__":
    main()
