# WATER POTABILITY PREDICTION USING MACHINE LEARNING
# Install required libraries:
# pip install pandas numpy matplotlib seaborn scikit-learn openpyxl joblib

import os
import zipfile
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
DATA_FILE = "water_potability.csv"
MODEL_FILE = "best_water_potability_model.joblib"

sns.set_theme(style="whitegrid")


def load_dataset(file_path):
    """Load either a real CSV file or an Excel workbook."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset '{file_path}' not found. Keep it in the same folder "
            "as this Python file or update DATA_FILE."
        )

    # The supplied dataset may be an Excel workbook with a .csv filename.
    if zipfile.is_zipfile(file_path):
        return pd.read_excel(file_path)

    return pd.read_csv(file_path)


def main():
    # 1. Load dataset
    df = load_dataset(DATA_FILE)
    print("\\nDATASET LOADED SUCCESSFULLY")
    print("Dataset shape:", df.shape)
    print(df.head())

    # 2. Explore dataset
    print("\\nDATASET INFORMATION")
    df.info()

    print("\\nSTATISTICAL SUMMARY")
    print(df.describe())

    print("\\nMISSING VALUES")
    print(df.isnull().sum())

    print("\\nDUPLICATE ROWS:", df.duplicated().sum())

    if "Potability" not in df.columns:
        raise ValueError("The dataset must contain a 'Potability' column.")

    # 3. Clean dataset
    data = df.copy()

    # Convert columns to numeric values.
    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.drop_duplicates()
    data = data.dropna(subset=["Potability"])
    data = data[data["Potability"].isin([0, 1])].copy()
    data["Potability"] = data["Potability"].astype(int)

    X = data.drop(columns=["Potability"])
    y = data["Potability"]

    # Drop feature columns that contain no usable values.
    empty_columns = X.columns[X.isna().all()].tolist()
    if empty_columns:
        print("\\nDropping empty columns:", empty_columns)
        X = X.drop(columns=empty_columns)

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    if not numeric_features:
        raise ValueError("No numeric feature columns found.")

    print("\\nCLEANED DATASET SHAPE:", data.shape)
    print("\\nMISSING FEATURE VALUES:")
    print(X.isnull().sum())

    # 4. Check class balance
    print("\\nPOTABILITY CLASS COUNTS")
    print(y.value_counts().sort_index())

    class_counts = y.value_counts().sort_index()
    class_labels = ["Non-potable (0)", "Potable (1)"]

    plt.figure(figsize=(6, 4))
    sns.barplot(x=class_labels, y=[
        class_counts.get(0, 0), class_counts.get(1, 0)
    ])
    plt.title("Distribution of Potability Classes")
    plt.xlabel("Water class")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.show()

    # 5. Visualize feature distributions
    X.hist(figsize=(14, 10), bins=25, edgecolor="black")
    plt.suptitle("Distribution of Water Quality Features", y=1.02)
    plt.tight_layout()
    plt.show()

    # 6. Correlation heatmap
    plt.figure(figsize=(11, 8))
    correlation = data[numeric_features + ["Potability"]].corr()
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # 7. Boxplots for features by potability class
    for feature in numeric_features:
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=data, x="Potability", y=feature)
        plt.title(f"{feature} by Potability Class")
        plt.xlabel("Potability (0 = Non-potable, 1 = Potable)")
        plt.tight_layout()
        plt.show()

    # 8. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\\nTRAINING ROWS:", len(X_train))
    print("TESTING ROWS:", len(X_test))

    # 9. Build machine-learning pipelines.
    # Imputation is fitted only on training data to avoid data leakage.
    logistic_model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ))
    ])

    decision_tree_model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            random_state=RANDOM_STATE, class_weight="balanced"
        ))
    ])

    random_forest_model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    models = {
        "Logistic Regression": logistic_model,
        "Decision Tree": decision_tree_model,
        "Random Forest": random_forest_model
    }

    # 10. Train models
    print("\\nTRAINING MODELS")
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(name, "training completed.")

    # 11. Evaluate models
    results = []

    for name, model in models.items():
        predictions = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_test, predictions, zero_division=0
            )
        })

    results_df = pd.DataFrame(results).sort_values(
        by="F1-score", ascending=False
    ).reset_index(drop=True)

    print("\\nMODEL PERFORMANCE COMPARISON")
    print(results_df.to_string(index=False))

    # 12. Classification reports and confusion matrices
    for name, model in models.items():
        predictions = model.predict(X_test)

        print(f"\\nCLASSIFICATION REPORT: {name}")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-potable (0)", "Potable (1)"],
            zero_division=0
        ))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=[0, 1],
            display_labels=["Non-potable", "Potable"],
            cmap="Blues",
            values_format="d"
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        plt.show()

    # 13. Feature importance for tree-based models
    for name in ["Decision Tree", "Random Forest"]:
        fitted_model = models[name].named_steps["model"]
        importance = pd.Series(
            fitted_model.feature_importances_,
            index=numeric_features
        ).sort_values(ascending=False)

        print(f"\\nFEATURE IMPORTANCE - {name}")
        print(importance)

        plt.figure(figsize=(8, 5))
        sns.barplot(x=importance.values, y=importance.index)
        plt.title(f"Feature Importance - {name}")
        plt.xlabel("Importance")
        plt.ylabel("Water quality feature")
        plt.tight_layout()
        plt.show()

    # 14. Predict a sample reading using training-set median values.
    sample = X_train.median(numeric_only=True).to_frame().T
    sample = sample[numeric_features]

    best_model_name = results_df.loc[0, "Model"]
    best_model = models[best_model_name]
    sample_prediction = int(best_model.predict(sample)[0])

    print("\\nSAMPLE WATER READING")
    print(sample)
    print("\\nBEST MODEL BY TEST F1-SCORE:", best_model_name)
    print(
        "PREDICTED CLASS:",
        "Potable (1)" if sample_prediction == 1
        else "Non-potable (0)"
    )

    if hasattr(best_model, "predict_proba"):
        probabilities = best_model.predict_proba(sample)[0]
        print("CLASS PROBABILITIES:")
        for label, probability in zip(best_model.classes_, probabilities):
            print(f"Class {label}: {probability:.4f}")

    # 15. Save the best fitted pipeline.
    joblib.dump(best_model, MODEL_FILE)
    print(f"\\nBest model saved as: {MODEL_FILE}")

    print("\\nPROJECT COMPLETED SUCCESSFULLY.")
    print(
        "Note: This educational model cannot certify drinking-water safety. "
        "Use approved laboratory testing for real safety decisions."
    )


if __name__ == "__main__":
    main()
