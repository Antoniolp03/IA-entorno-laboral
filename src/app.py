from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
MODELO_CATEGORIA_PATH = BASE_DIR / "models" / "modelo_categoria.joblib"
MODELO_PRIORIDAD_PATH = BASE_DIR / "models" / "modelo_prioridad.joblib"
MATRIZ_CONFUSION_PATH = BASE_DIR / "docs" / "matriz_confusion.png"

EJEMPLOS = [
    (
        "Ejemplo 1: VPN / Red",
        "Desde esta mañana no me conecta la VPN corporativa ni tengo acceso a internet en la oficina. Estamos completamente parados, urge muchísimo.",
    ),
    (
        "Ejemplo 2: Portátil / Hardware",
        "La pantalla del portátil parpadea continuamente y los puertos USB no reconocen el ratón ni el teclado. Me está retrasando el trabajo de hoy.",
    ),
    (
        "Ejemplo 3: Permisos / Accesos",
        "Hola soporte, necesito solicitar permiso de lectura en la carpeta compartida del proyecto. No es urgente, cuando podáis revisarlo.",
    ),
]


@st.cache_resource
def cargar_modelos():
    """Carga los modelos entrenados de categoría y prioridad."""
    modelo_categoria = joblib.load(MODELO_CATEGORIA_PATH)
    modelo_prioridad = joblib.load(MODELO_PRIORIDAD_PATH)
    return modelo_categoria, modelo_prioridad


def seleccionar_ejemplo(texto: str) -> None:
    st.session_state["texto_ticket"] = texto


def main() -> None:
    st.set_page_config(
        page_title="Clasificador de Tickets IT",
        page_icon="🎫",
        layout="centered",
    )

    st.title("🎫 Clasificador de Tickets de Soporte IT")
    st.write(
        "Escribe la descripción de una incidencia para predecir automáticamente su "
        "**categoría** y **prioridad**."
    )

    if not MODELO_CATEGORIA_PATH.exists() or not MODELO_PRIORIDAD_PATH.exists():
        st.error(
            "No se encontraron los modelos entrenados. Ejecuta primero "
            "`uv run python src/train.py`."
        )
        st.stop()

    modelo_categoria, modelo_prioridad = cargar_modelos()

    st.session_state.setdefault("texto_ticket", "")

    st.subheader("Ejemplos rápidos")
    cols_ejemplos = st.columns(len(EJEMPLOS))
    for col, (etiqueta, texto_ejemplo) in zip(cols_ejemplos, EJEMPLOS):
        with col:
            st.button(
                etiqueta,
                on_click=seleccionar_ejemplo,
                args=(texto_ejemplo,),
                width="stretch",
            )

    texto = st.text_area(
        "Descripción de la incidencia",
        key="texto_ticket",
        height=140,
        placeholder="Ej: No puedo iniciar sesión en mi cuenta corporativa tras cambiar la contraseña...",
    )

    if st.button("Clasificar", type="primary"):
        texto_limpio = texto.strip()
        if len(texto_limpio) < 10:
            st.warning(
                "Por favor, introduce una descripción de al menos 10 caracteres "
                "para poder clasificar la incidencia."
            )
        else:
            probs_cat = modelo_categoria.predict_proba([texto_limpio])[0]
            clases_cat = modelo_categoria.classes_
            idx_cat = int(probs_cat.argmax())
            categoria_pred = str(clases_cat[idx_cat])
            confianza_cat = float(probs_cat[idx_cat] * 100)

            probs_prio = modelo_prioridad.predict_proba([texto_limpio])[0]
            clases_prio = modelo_prioridad.classes_
            idx_prio = int(probs_prio.argmax())
            prioridad_pred = str(clases_prio[idx_prio])
            confianza_prio = float(probs_prio[idx_prio] * 100)

            st.subheader("Resultado de la clasificación")
            col1, col2, col3 = st.columns(3)
            col1.metric("Categoría predicha", categoria_pred)
            col2.metric("Prioridad estimada", prioridad_pred)
            col3.metric("Confianza (categoría)", f"{confianza_cat:.1f}%")
            st.caption(f"Confianza en la prioridad estimada: {confianza_prio:.1f}%")

            st.subheader("Probabilidades por categoría (%)")
            df_probs = pd.DataFrame(
                {
                    "Categoría": clases_cat,
                    "Probabilidad (%)": (probs_cat * 100).round(2),
                }
            ).sort_values("Probabilidad (%)", ascending=False)
            st.bar_chart(
                df_probs.set_index("Categoría"),
                horizontal=True,
                x_label="Probabilidad (%)",
                y_label="Categoría",
            )

    st.divider()
    with st.expander("Ver matriz de confusión del modelo de categorías"):
        if MATRIZ_CONFUSION_PATH.exists():
            st.image(
                str(MATRIZ_CONFUSION_PATH),
                caption="Matriz de confusión en el conjunto de prueba (Categorías)",
                width="stretch",
            )
        else:
            st.info(
                "No se encontró la imagen `docs/matriz_confusion.png`. "
                "Ejecuta `uv run python src/train.py` para generarla."
            )


if __name__ == "__main__":
    main()
