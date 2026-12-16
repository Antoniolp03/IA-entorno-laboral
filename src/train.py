from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"


def build_pipeline() -> Pipeline:
    """Crea el pipeline de vectorización TF-IDF y regresión logística."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def save_confusion_matrix(y_true, y_pred, labels: list[str], output_path: Path) -> None:
    """Genera y guarda la matriz de confusión como imagen PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_title("Matriz de confusión - Categorías", fontsize=13, pad=12)
    ax.set_xlabel("Categoría predicha", fontsize=11)
    ax.set_ylabel("Categoría real", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(DATA_PATH).dropna(subset=["texto", "categoria", "prioridad"])

    # Dividir antes de vectorizar para evitar data leakage
    (
        X_train,
        X_test,
        y_cat_train,
        y_cat_test,
        y_prio_train,
        y_prio_test,
    ) = train_test_split(
        df["texto"],
        df["categoria"],
        df["prioridad"],
        test_size=0.2,
        random_state=42,
        stratify=df["categoria"],
    )

    # 1. Modelo de categoría
    modelo_categoria = build_pipeline()
    modelo_categoria.fit(X_train, y_cat_train)
    y_cat_pred = modelo_categoria.predict(X_test)
    f1_cat = f1_score(y_cat_test, y_cat_pred, average="macro")

    print("=== Modelo de Categoría ===")
    print(classification_report(y_cat_test, y_cat_pred))
    print(f"F1-macro (Categoría): {f1_cat:.4f}\n")

    # 2. Modelo de prioridad
    modelo_prioridad = build_pipeline()
    modelo_prioridad.fit(X_train, y_prio_train)
    y_prio_pred = modelo_prioridad.predict(X_test)
    f1_prio = f1_score(y_prio_test, y_prio_pred, average="macro")

    print("=== Modelo de Prioridad ===")
    print(classification_report(y_prio_test, y_prio_pred))
    print(f"F1-macro (Prioridad): {f1_prio:.4f}\n")

    # Guardar modelos
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cat_model_path = MODELS_DIR / "modelo_categoria.joblib"
    prio_model_path = MODELS_DIR / "modelo_prioridad.joblib"
    joblib.dump(modelo_categoria, cat_model_path)
    joblib.dump(modelo_prioridad, prio_model_path)

    # Guardar matriz de confusión de categorías
    labels_cat = sorted(df["categoria"].unique())
    cm_path = DOCS_DIR / "matriz_confusion.png"
    save_confusion_matrix(y_cat_test, y_cat_pred, labels_cat, cm_path)

    print(f"Modelos guardados en: {cat_model_path} y {prio_model_path}")
    print(f"Matriz de confusión guardada en: {cm_path}")


if __name__ == "__main__":
    main()
