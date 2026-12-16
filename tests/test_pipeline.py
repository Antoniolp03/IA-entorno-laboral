from pathlib import Path

import joblib
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"
MODELO_CATEGORIA_PATH = BASE_DIR / "models" / "modelo_categoria.joblib"
MODELO_PRIORIDAD_PATH = BASE_DIR / "models" / "modelo_prioridad.joblib"


def test_dataset_exists_columns_and_no_nulls() -> None:
    """Comprueba que el dataset existe, tiene las columnas esperadas y sin nulos."""
    assert DATA_PATH.exists(), f"No se encontró el dataset en {DATA_PATH}"

    df = pd.read_csv(DATA_PATH)
    expected_columns = {"texto", "categoria", "prioridad"}
    assert expected_columns.issubset(df.columns)
    assert len(df) > 0
    assert not df[list(expected_columns)].isna().any().any()


def test_models_exist_and_load() -> None:
    """Comprueba que los modelos guardados existen y cargan correctamente."""
    assert MODELO_CATEGORIA_PATH.exists(), f"Falta {MODELO_CATEGORIA_PATH}"
    assert MODELO_PRIORIDAD_PATH.exists(), f"Falta {MODELO_PRIORIDAD_PATH}"

    modelo_categoria = joblib.load(MODELO_CATEGORIA_PATH)
    modelo_prioridad = joblib.load(MODELO_PRIORIDAD_PATH)

    assert hasattr(modelo_categoria, "predict")
    assert hasattr(modelo_categoria, "predict_proba")
    assert hasattr(modelo_prioridad, "predict")
    assert hasattr(modelo_prioridad, "predict_proba")


def test_prediction_valid_category_priority_and_probability() -> None:
    """Comprueba predicción válida y probabilidades en [0, 1] para un texto de ejemplo."""
    df = pd.read_csv(DATA_PATH)
    valid_categories = set(df["categoria"].unique())
    valid_priorities = set(df["prioridad"].unique())

    modelo_categoria = joblib.load(MODELO_CATEGORIA_PATH)
    modelo_prioridad = joblib.load(MODELO_PRIORIDAD_PATH)

    sample = [
        "No puedo conectar a la VPN corporativa ni abrir el correo desde esta mañana, urge."
    ]

    pred_cat = modelo_categoria.predict(sample)[0]
    probs_cat = modelo_categoria.predict_proba(sample)[0]
    max_prob_cat = float(probs_cat.max())

    pred_prio = modelo_prioridad.predict(sample)[0]
    probs_prio = modelo_prioridad.predict_proba(sample)[0]
    max_prob_prio = float(probs_prio.max())

    assert pred_cat in valid_categories
    assert pred_prio in valid_priorities
    assert 0.0 <= max_prob_cat <= 1.0
    assert 0.0 <= max_prob_prio <= 1.0
    assert float(probs_cat.sum()) == pytest.approx(1.0)
    assert float(probs_prio.sum()) == pytest.approx(1.0)


def test_robustness_short_and_special_symbol_inputs() -> None:
    """Comprueba que textos muy cortos o con símbolos raros no lanzan excepciones."""
    modelo_categoria = joblib.load(MODELO_CATEGORIA_PATH)
    modelo_prioridad = joblib.load(MODELO_PRIORIDAD_PATH)

    edge_inputs = ["", "   ", "a", "???", "!!!@@@###$$$%%%", "12345", "🔧🔥💻"]

    for text in edge_inputs:
        pred_cat = modelo_categoria.predict([text])[0]
        probs_cat = modelo_categoria.predict_proba([text])[0]
        pred_prio = modelo_prioridad.predict([text])[0]
        probs_prio = modelo_prioridad.predict_proba([text])[0]

        assert pred_cat in set(modelo_categoria.classes_)
        assert pred_prio in set(modelo_prioridad.classes_)
        assert all(0.0 <= float(p) <= 1.0 for p in probs_cat)
        assert all(0.0 <= float(p) <= 1.0 for p in probs_prio)
