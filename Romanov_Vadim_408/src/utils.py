"""
Общие утилиты для лабораторных работ 1–5.
Загрузка данных, метрики, визуализация, train/test split.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_beed(path=None):
    """Загрузка BEED (классификация, 4 класса)."""
    path = path or DATA_DIR / "BEED_Data.csv"
    df = pd.read_csv(path)
    X = df.drop(columns=["y"]).values.astype(np.float64)
    y = df["y"].values.astype(int)
    feature_names = [f"X{i}" for i in range(1, 17)]
    return X, y, feature_names


def load_air_quality(path=None, target="C6H6(GT)"):
    """
    Загрузка Air Quality.
    Целевая переменная по умолчанию — C6H6(GT) (бензол).
    Пропущенные значения (-200) заменяются на NaN и удаляются строки.
    """
    path = path or DATA_DIR / "AirQualityUCI.csv"
    df = pd.read_csv(path, sep=";", decimal=",")
    # убираем пустые столбцы
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    # заменяем -200 на NaN
    df = df.replace(-200, np.nan)
    # удаляем строки с пропусками в ключевых колонках
    sensor_cols = [
        "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
        "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH", target
    ]
    df = df.dropna(subset=sensor_cols)
    feature_cols = [
        "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
        "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"
    ]
    X = df[feature_cols].values.astype(np.float64)
    y = df[target].values.astype(np.float64)
    return X, y, feature_cols


def classification_metrics(y_true, y_pred, y_proba=None, average="macro"):
    """Словарь метрик классификации."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
        except Exception:
            metrics["roc_auc_ovr"] = np.nan
    return metrics


def regression_metrics(y_true, y_pred):
    """Словарь метрик регрессии."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def print_metrics(title, metrics):
    print(f"\n=== {title} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


def plot_confusion_matrix(y_true, y_pred, labels=None, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.show()


def prepare_classification_data(test_size=0.2, random_state=42, scale=True):
    X, y, names = load_beed()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, names, scaler


def prepare_regression_data(test_size=0.2, random_state=42, scale=True):
    X, y, names = load_air_quality()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, names, scaler
