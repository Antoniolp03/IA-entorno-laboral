# Clasificador de incidencias de soporte IT

[IA-entorno-laboral en GitHub](https://github.com/Antoniolp03/IA-entorno-laboral) · Proyecto académico en pareja · [Licencia MIT](LICENSE)

Cuando llega una incidencia a soporte, el equipo debe decidir quién puede resolverla y con qué urgencia atenderla. Esta aplicación analiza una descripción en español y propone una **categoría** y una **prioridad**. Por ejemplo, ante una caída de la VPN que paraliza toda la oficina, la demo propuso *Redes y Conectividad* y prioridad *Alta*.

El objetivo es facilitar la primera revisión del ticket. La persona responsable puede consultar las probabilidades y valorar si la propuesta encaja con el impacto real. La demo se limita a clasificar una incidencia cada vez. La asignación a técnicos y el seguimiento quedan fuera del alcance.

## Instalación y ejecución de la demo

Se necesita **Git** para clonar el repositorio, **uv** para gestionar el entorno, **Python 3.14** y un navegador. El archivo `.python-version` selecciona la rama 3.14. Si falta el intérprete, se puede instalar con `uv python install 3.14`.

Desde una terminal, ejecuta los siguientes comandos. Si ya tienes el proyecto, abre su carpeta raíz y empieza en `uv sync --locked`.

```bash
git clone https://github.com/Antoniolp03/IA-entorno-laboral.git
cd IA-entorno-laboral
uv sync --locked
uv run --locked streamlit run src/app.py
```

El repositorio incluye los dos modelos entrenados. La primera ejecución de la demo puede usarlos directamente. La clasificación se realiza en local y no requiere una cuenta de IA ni claves de API.

1. Abre la dirección local que muestra Streamlit en la terminal, normalmente `http://localhost:8501`.
2. Elige uno de los tres ejemplos rápidos o escribe una incidencia de al menos diez caracteres. Prueba con «La impresora de la sala no imprime a doble cara. Puedo seguir trabajando sin problema, cuando podáis.»
3. Pulsa **Clasificar**. Para ese texto obtuvimos *Hardware* (32,3 %) y prioridad *Baja* (99,1 %). Cada porcentaje corresponde a un modelo distinto.
4. Consulta el gráfico de probabilidades y despliega la matriz de confusión al final de la página. Después, prueba con «Fallo» para comprobar el aviso de longitud mínima.
5. Detén el servidor con `Ctrl+C` en la terminal.

### Estructura del repositorio

| Ruta | Función |
|---|---|
| [data/tickets.csv](data/tickets.csv) | Descripciones de incidencias y etiquetas de referencia. |
| [src/train.py](src/train.py) | Preparación de datos, entrenamiento, evaluación y guardado. |
| [src/app.py](src/app.py) | Entrada de la demo en Streamlit. Carga los modelos en caché con `@st.cache_resource`. |
| [models/](models/) | Modelos de categoría y prioridad en formato Joblib. |
| [docs/matriz_confusion.png](docs/matriz_confusion.png) | Comparación de categorías reales y predichas. |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Cuatro pruebas automáticas con pytest. |
| [pyproject.toml](pyproject.toml) y [uv.lock](uv.lock) | Dependencias declaradas y versiones resueltas para reproducir el entorno. |

## Datos y aprendizaje supervisado

Elegimos **aprendizaje supervisado** porque cada descripción ya tiene dos etiquetas conocidas. El sistema aprende de esos ejemplos para clasificar textos nuevos. El CSV contiene 1.800 filas, sin valores nulos ni descripciones idénticas en la revisión comprobada.

| Columna | Contenido |
|---|---|
| `texto` | Descripción libre en español. Es la única entrada de ambos modelos. |
| `categoria` | Redes y Conectividad (385), Software y Aplicaciones (376), Hardware (375), Accesos y Cuentas (349) y Correo y Colaboración (315). |
| `prioridad` | Alta (585), Media (820) y Baja (395). |

### Algoritmo y entrenamiento

Una avería de red puede afectar a una persona o paralizar una oficina entera. Por eso tratamos la categoría y la prioridad como dos problemas de clasificación independientes. Ambos usan la misma arquitectura de scikit-learn.

1. **Preparación.** pandas lee el CSV y descarta las filas que carezcan de texto o de alguna etiqueta. Se reservan 1.440 incidencias para entrenamiento y 360 para prueba, con `random_state=42` y estratificación por categoría. Ambos modelos utilizan la misma división.
2. **Representación del texto.** Cada `Pipeline` ajusta un `TfidfVectorizer(ngram_range=(1, 2))` únicamente con el conjunto de entrenamiento. Así aprende el peso de palabras y pares consecutivos, como «sin internet», sin incorporar información del conjunto de prueba al vocabulario.
3. **Clasificación.** La regresión logística permite estimar probabilidades por clase a partir de esos pesos. Se fijan `max_iter=1000` y `class_weight="balanced"` para dar más peso a las clases menos frecuentes. La aplicación muestra la clase con mayor probabilidad para cada objetivo.
4. **Evaluación.** El programa imprime precisión, sensibilidad, F1 y número de ejemplos por clase. El F1 macro promedia el F1 de todas las clases con el mismo peso. Esto permite apreciar el rendimiento de etiquetas menos frecuentes, como *Baja*.

### Cómo repetir el entrenamiento y las pruebas

Desde la raíz del proyecto y con la demo detenida, ejecuta lo siguiente.

```bash
uv run --locked pytest -v
uv run --locked python src/train.py
uv run --locked pytest -q
```

**El entrenamiento sobrescribe** `models/modelo_categoria.joblib`, `models/modelo_prioridad.joblib` y `docs/matriz_confusion.png`. Para conservar los originales, utiliza un clon aparte. Si faltan los modelos, ejecuta el entrenamiento antes de las pruebas. Reinicia Streamlit para cargar los archivos recién generados.

## Herramientas de IA y reparto del trabajo

Una persona de la pareja desarrolló la aplicación con Google Antigravity. La otra verificó el proyecto en un segundo equipo con ayuda de ChatGPT y Codex. Las herramientas de IA apoyaron el desarrollo y la revisión. Los dos modelos de scikit-learn realizan las predicciones de la demo.

| Herramienta y categoría | Propósito e integración | Ventaja observada | Limitación y control |
|---|---|---|---|
| **Google Antigravity** · Programación con agentes | Desde el editor y la terminal, configurar el entorno, implementar el entrenamiento y la interfaz y crear pruebas. | Permitió dividir el desarrollo en cuatro tareas con archivos y comandos de comprobación concretos. | Un agente puede modificar archivos fuera del alcance o añadir dependencias innecesarias. Conviene revisar los cambios y limitar los permisos. |
| **ChatGPT con Codex** · Verificación y documentación | Usar la conversación, el repositorio, la terminal y el navegador para revisar datos, ejecutar pruebas, interpretar métricas y redactar la memoria. | Permitió contrastar las predicciones de la web con los modelos guardados y detectar una prioridad dudosa. | Puede interpretar mal un resultado o inventar datos. Las cifras se contrastaron con las salidas reales. Conviene evitar compartir incidencias confidenciales. |

## Bitácora de uso de IA

Las cuatro primeras entradas reproducen los prompts originales de Google Antigravity y la quinta recoge el prompt original de verificación enviado a ChatGPT. Los enlaces permiten revisar los cambios de cada fase.

### 1. Entorno y datos · Google Antigravity

> Ya tengo el entorno de `uv` creado y el dataset en `data/tickets.csv`.
>
> 1. Instala con `uv add` las librerías: pandas, scikit-learn, joblib, streamlit, matplotlib y seaborn.
>
> 2. Instala con `uv add --dev` la librería: pytest.
>
> 3. Crea las carpetas vacías: `src`, `models`, `docs` y `tests`.
>
> 4. Edita `.gitignore` para Python y `uv` (ignorando `.venv/`, `__pycache__/` y `.pytest_cache/`, pero manteniendo `pyproject.toml` y `uv.lock`).
>
> No uses pip ni requirements.txt.

Decidimos conservar `pyproject.toml` y `uv.lock` en Git y excluir el entorno virtual y las cachés. Así, cada integrante puede crear su propio entorno con las mismas versiones. [Configuración inicial](https://github.com/Antoniolp03/IA-entorno-laboral/commit/48cdad86b81e5d1038ce83721fa280e7cada4305).

### 2. Entrenamiento · Google Antigravity

> Crea un script sencillo en `src/train.py` que lea `data/tickets.csv` (columnas: `texto`, `categoria`, `prioridad`) y haga lo siguiente:
>
> 1. Divida los datos en entrenamiento (80%) y prueba (20%) con `train_test_split(..., random_state=42)` ANTES de vectorizar el texto para evitar data leakage.
>
> 2. Entrene dos `Pipeline` de scikit-learn usando `TfidfVectorizer(ngram_range=(1, 2))` y `LogisticRegression(max_iter=1000, class_weight="balanced")`: uno para predecir `categoria` y otro para predecir `prioridad`.
>
> 3. Imprima por consola el `classification_report` y el `F1-macro` de ambos modelos.
>
> 4. Guarde los dos modelos en `models/modelo_categoria.joblib` y `models/modelo_prioridad.joblib`.
>
> 5. Guarde una imagen limpia con la matriz de confusión de categorías en `docs/matriz_confusion.png`.
>
> Ejecútalo con `uv run python src/train.py` y enséñame los resultados.

La instrucción de separar los datos antes de aprender el vocabulario previene una fuga de información. En el [script de entrenamiento](https://github.com/Antoniolp03/IA-entorno-laboral/commit/d6c74f782e9c907b76b7455bae479f3cd3b36e4f) comprobamos que la división precede al ajuste de ambos modelos.

### 3. Interfaz · Google Antigravity

> Crea una aplicación web sencilla en `src/app.py` con Streamlit para probar el clasificador de tickets de soporte IT:
>
> 1. Carga `models/modelo_categoria.joblib` y `models/modelo_prioridad.joblib` usando `@st.cache_resource`.
>
> 2. Pon un cuadro de texto para escribir una incidencia y 3 botones con ejemplos rápidos en español para probar con un clic.
>
> 3. Al pulsar "Clasificar", muestra claramente: la categoría predicha, la prioridad estimada, el porcentaje de confianza y un gráfico simple con las probabilidades por categoría.
>
> 4. Si el usuario deja el campo vacío o escribe menos de 10 caracteres, muestra un aviso en vez de dar error.
>
> 5. Añade un desplegable al final que muestre la imagen `docs/matriz_confusion.png`.
>
> Lánzala con `uv run streamlit run src/app.py` para comprobar que abre sin errores.

Decidimos mostrar la distribución por categoría para poder comparar alternativas cuando la primera opción tiene poca ventaja. Los ejemplos rápidos permiten repetir la demostración. [Implementación de Streamlit](https://github.com/Antoniolp03/IA-entorno-laboral/commit/668af8d11289be5b60db77e0024be769678b5186).

### 4. Pruebas automáticas · Google Antigravity

> Crea 4 tests sencillos en `tests/test_pipeline.py` usando `pytest` que comprueben:
>
> 1. Que `data/tickets.csv` existe, tiene las columnas `texto`, `categoria` y `prioridad` y no tiene nulos.
>
> 2. Que los modelos guardados en `models/` existen y cargan correctamente.
>
> 3. Que al pasar un texto de ejemplo, el modelo devuelve una categoría válida, una prioridad válida y una probabilidad entre 0 y 1.
>
> 4. Que si se pasa un texto muy corto o con símbolos raros, el modelo no rompe con una excepción.
>
> Ejecuta `uv run pytest` y asegúrate de que pasan todos los tests.

Las [pruebas](https://github.com/Antoniolp03/IA-entorno-laboral/commit/cdf99399ca112852596df722c40e2eac58146946) comprueban que los modelos toleran entradas anómalas. La interfaz aplica además una regla de longitud mínima para evitar clasificar descripciones insuficientes.

### 5. Verificación independiente y documentación · ChatGPT con Codex

> Actúa como un ingeniero de QA especializado en Python, Machine Learning y pruebas de software.
>
> Estoy realizando una actividad académica en pareja. Mi compañero ha desarrollado, utilizando Google Antigravity y `uv`, una aplicación de clasificación automática de incidencias que predice su categoría y prioridad y dispone de una interfaz web en Streamlit.
>
> Mi responsabilidad es comprobar que el proyecto funciona correctamente en un ordenador diferente al utilizado durante su desarrollo.
>
> Realiza las siguientes tareas:
>
> ### 1. Preparación del entorno
>
> - Descarga o clona el repositorio de GitHub: [URL DEL REPOSITORIO].
> - Comprueba la estructura del proyecto y lee el README, el `pyproject.toml` y los archivos de configuración.
> - Instala las dependencias utilizando `uv` y respeta las versiones establecidas en el proyecto.
> - Comprueba que no existen dependencias de rutas absolutas ni configuraciones exclusivas del ordenador de mi compañero.
>
> ### 2. Ejecución de las pruebas automáticas
>
> - Localiza y ejecuta todas las pruebas existentes.
> - Comprueba cuántas pruebas se ejecutan, cuántas pasan y cuántas fallan.
> - Guarda una captura de pantalla de la terminal mostrando los resultados reales de las pruebas.
>
> ### 3. Comprobación del modelo
>
> - Ejecuta el proceso de entrenamiento siguiendo las instrucciones del proyecto.
> - Comprueba que el programa carga correctamente el archivo `tickets.csv`.
> - Verifica que el modelo predice tanto la categoría como la prioridad de las incidencias.
> - Comprueba las métricas de evaluación disponibles y que el modelo se guarda correctamente.
> - Guarda una captura de pantalla donde aparezcan los resultados reales del entrenamiento y la evaluación.
>
> ### 4. Comprobación de Streamlit
>
> - Inicia la aplicación web.
> - Accede a ella mediante el navegador.
> - Introduce al menos cinco incidencias diferentes en español para comprobar su funcionamiento.
> - Verifica que se muestran correctamente la categoría y la prioridad.
> - Guarda una captura de pantalla de la aplicación funcionando con una incidencia introducida y su correspondiente predicción.
>
> ### 5. Informe de comprobación
>
> Proporciona un resumen que incluya:
>
> - Entorno utilizado.
> - Comandos ejecutados.
> - Resultado de las pruebas automáticas.
> - Métricas obtenidas por el modelo.
> - Resultado de las pruebas manuales.
> - Errores o limitaciones detectados.
> - Conclusión sobre la portabilidad y el funcionamiento del proyecto.
>
> ### 6. Entregables
>
> Guarda las tres capturas reales en una carpeta llamada `evidencias`:
>
> - `01_tests.png`
> - `02_resultados_modelo.png`
> - `03_streamlit.png`
>
> **Restricciones importantes:**
>
> - No modifiques el código fuente sin mi autorización.
> - No inventes métricas, resultados ni capturas de pantalla.
> - Si detectas algún error, documenta su causa y propón una solución antes de modificar nada.
> - Si no puedes realizar una captura directamente, indícame exactamente cómo obtenerla manualmente.
> - No realices commits ni pushes sin mi autorización.
> - El objetivo es verificar de forma independiente el trabajo de mi compañero, no volver a desarrollar el programa.
>
> Ejecuta realmente las comprobaciones; no te limites a explicarme cómo realizarlas.

La solicitud inicial omitía la URL y la terminal no encontraba Git en el `PATH`. Recuperamos la URL desde `.git/config` y ejecutamos Git mediante su ruta de instalación. Verificamos que el clon y la copia local correspondían a la misma revisión. El README inicial solo contenía el título. Esta ampliación recoge los comandos comprobados, las decisiones técnicas y los resultados.

## Verificación y resultados

El 16 de diciembre de 2026 se verificó la revisión `cdf9939` en Windows x64 con Python 3.14.2, uv 0.12.21, scikit-learn 1.10.0, Streamlit 1.68.0 y pytest 9.2.0. La instalación respetó el archivo de bloqueo. Los scripts localizan los datos y modelos desde su propia ubicación mediante `pathlib`, lo que permitió ejecutar el proyecto desde otra carpeta.

**Pruebas automáticas.** Pasaron las cuatro pruebas antes y después del entrenamiento, sin fallos ni omisiones. Los modelos regenerados produjeron las mismas etiquetas que los originales en las 1.800 filas. Para medir la calidad predictiva se utilizaron únicamente las 360 filas reservadas para prueba.

| Objetivo | Aciertos | Exactitud | Precisión macro | Sensibilidad macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| Categoría | 342/360 | 95,00 % | 0,95 | 0,95 | 0,9481 |
| Prioridad | 312/360 | 86,67 % | 0,86 | 0,85 | 0,8524 |

**Prueba de la demo.** Se introdujeron siete incidencias en Microsoft Edge mediante Playwright. Las dos etiquetas y sus porcentajes coincidieron en los siete casos con las salidas directas de los modelos guardados. La tabla resume los textos introducidos.

| Incidencia | Categoría predicha | Prioridad estimada |
|---|---|---|
| El portátil no reconoce el teclado ni el ratón USB | Hardware | Alta |
| Caída de VPN e internet en toda la oficina | Redes y Conectividad | Alta |
| Solicitud de lectura de una carpeta que puede esperar | Accesos y Cuentas | Alta |
| Outlook no recibe correos ni envía adjuntos | Correo y Colaboración | Alta |
| Excel se cierra al abrir hojas de cálculo | Software y Aplicaciones | Alta |
| La impresora no imprime a doble cara | Hardware | Baja |
| La aplicación de contabilidad se bloquea al abrir facturas | Software y Aplicaciones | Media |

### Incidencias detectadas y lecciones aprendidas

- **Prioridad dudosa.** Las cinco primeras incidencias recibieron prioridad *Alta*. Añadimos dos casos y obtuvimos *Baja* y *Media*. En la solicitud «No es urgente, puede esperar», el modelo asignó un 41,8 % a *Alta* y un 37,1 % a *Baja*. La comprobación directa confirmó el origen de la predicción. Queda pendiente evaluar cómo influyen las negaciones mediante pares de frases y revisar los casos con probabilidades próximas.
- **Gráfico de probabilidades.** La captura de la demo muestra los títulos de los ejes intercambiados. Queda pendiente ajustar las etiquetas del gráfico horizontal en `src/app.py` y comprobar el resultado en el navegador.
- **Alcance de las pruebas.** Las cuatro pruebas verifican el funcionamiento técnico. Una etiqueta válida puede ser inadecuada para la incidencia. La prioridad *Baja* obtuvo el menor F1 (0,80). Antes de usar el sistema en otro entorno convendría evaluarlo con incidencias nuevas etiquetadas por personal de soporte.

### Evidencias de la ejecución

La carpeta local `evidencias/` reúne el informe y las capturas originales de pytest, el entrenamiento y la demo.

<img src="evidencias/01_tests.png" alt="Terminal con las cuatro pruebas de pytest superadas" width="640">

<img src="evidencias/02_resultados_modelo.png" alt="Informes de clasificación y rutas de los modelos guardados" width="55%"> <img src="evidencias/03_streamlit.png" alt="Streamlit clasifica la incidencia de la impresora como Hardware de prioridad Baja" width="43%">

**Conclusión.** La instalación, el entrenamiento y la demo funcionaron en el segundo equipo sin errores bloqueantes. La categoría se predijo con mayor exactitud que la prioridad. La revisión humana resulta especialmente importante cuando el texto expresa poca urgencia y las dos primeras probabilidades están próximas.
