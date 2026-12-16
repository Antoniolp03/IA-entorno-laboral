# Verificación independiente del clasificador de incidencias

**16 de diciembre de 2026 · Resultado funcional favorable con observaciones**

La instalación, las pruebas, el entrenamiento y la clasificación web funcionaron en este equipo Windows desde una copia limpia de [GitHub](https://github.com/Antoniolp03/IA-entorno-laboral/tree/cdf99399ca112852596df722c40e2eac58146946). La principal limitación observada fue la interpretación de la urgencia. Conviene revisar las prioridades dudosas antes de asignar recursos.

## Entorno y reproducción

Usé el origen Git de la carpeta abierta porque la solicitud contenía un marcador de URL. El clon temporal y la copia local coincidían en la revisión cdf99399ca112852596df722c40e2eac58146946. El entrenamiento solo escribió en el clon.

Windows x64, compilación 26200, uv 0.12.21, CPython 3.14.2, pytest 9.2.0, pandas 3.1.2, scikit-learn 1.10.0, joblib 1.6.0 y Streamlit 1.68.0. El archivo .python-version selecciona 3.14 y pyproject.toml exige Python ≥3.14. uv instaló 51 paquetes con uv.lock sin cambios. Las herramientas de captura y automatización se instalaron aparte.

Comandos principales en PowerShell, con el directorio temporal como punto de partida para el clon. Git estaba instalado fuera del PATH de la sesión.

~~~powershell
$git = 'C:\Program Files\Git\cmd\git.exe'
& $git clone --depth 1 https://github.com/Antoniolp03/IA-entorno-laboral.git repo
Set-Location repo
& $git rev-parse HEAD
uv sync --locked
uv run --locked pytest -v
uv run --locked python src/train.py
Get-FileHash models/*,docs/*
uv run --locked pytest -q
uv run --locked streamlit run src/app.py --server.headless=true --server.address=127.0.0.1 --server.port=18501 --browser.gatherUsageStats=false
~~~

El README solo contiene el título. Identifiqué el entrenamiento por el aviso de src/app.py. El punto de entrada web es src/app.py. main.py solo imprime un saludo. Los scripts y las pruebas resuelven data/, models/ y docs/ desde la ubicación de sus archivos con pathlib. No detecté rutas fijas del desarrollador ni configuración local necesaria. El alcance se limita al equipo probado.

## Pruebas automáticas

Pytest descubrió las cuatro pruebas de tests/test_pipeline.py. Con los modelos distribuidos pasaron 4 de 4 en 12,87 s. Después de entrenar pasaron las mismas 4 de 4 en 3,55 s. Hubo cero fallos y cero omisiones en ambas ejecuciones. Cubren esquema y nulos del CSV, carga de modelos, etiquetas y probabilidades válidas y tolerancia a entradas cortas o símbolos. No exigen una calidad predictiva mínima.

![Primera ejecución de pytest](01_tests.png)

## Entrenamiento y evaluación

Pandas leyó las 1.800 filas de data/tickets.csv con texto, categoria y prioridad. No había nulos ni textos duplicados exactos. El programa separó 1.440 filas para entrenar y 360 para evaluar, con semilla 42 y estratificación por categoría. Cada modelo combina TF-IDF de unigramas y bigramas con regresión logística balanceada.

| Objetivo | Aciertos | Exactitud | Precisión macro | Sensibilidad macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| Categoría | 342/360 | 95,00 % | 0,95 | 0,95 | 0,9481 |
| Prioridad | 312/360 | 86,67 % | 0,86 | 0,85 | 0,8524 |

Recalculé los aciertos con los modelos recargados y la misma partición. La terminal redondea la exactitud a dos decimales. La prioridad Baja tuvo el menor F1 (0,80). Es una única partición interna y no permite estimar por sí sola el rendimiento en otra organización.

Se regeneraron models/modelo_categoria.joblib, models/modelo_prioridad.joblib y docs/matriz_confusion.png. La matriz mantuvo el mismo SHA-256. Los binarios cambiaron de hash, pero las etiquetas de ambos modelos coincidieron con las originales en las 1.800 filas. Esta comparación comprueba reproducibilidad de las predicciones, no exactitud sobre datos nuevos.

![Informes por clase y archivos guardados](02_resultados_modelo.png)

## Comprobación de la interfaz

Ejecuté los casos de uso en Microsoft Edge 159.0.4402.55 mediante Playwright en http://127.0.0.1:18501. Introduje cada texto en el formulario y pulsé Clasificar. En los siete casos coincidieron las dos etiquetas y sus porcentajes con la predicción directa de los modelos recargados. Los porcentajes son las confianzas mostradas por la aplicación. Estos ejemplos carecen de etiquetas de referencia verificadas.

| Incidencia introducida | Categoría | Prioridad |
|---|---|---|
| El portátil no reconoce el teclado ni el ratón USB. Puedo trabajar con otro equipo mientras lo revisáis. | Hardware (86.8%) | Alta (60.5%) |
| Se ha caído la VPN y toda la oficina está sin internet. Estamos completamente parados, urge. | Redes y Conectividad (54.9%) | Alta (85.5%) |
| Necesito permisos de lectura en la carpeta compartida del proyecto. No es urgente, puede esperar. | Accesos y Cuentas (65.6%) | Alta (41.8%) |
| Outlook no descarga correos nuevos desde ayer y no puedo enviar adjuntos. Me retrasa el trabajo. | Correo y Colaboración (75.9%) | Alta (43.9%) |
| Excel se cierra al abrir cualquier hoja de cálculo desde la última actualización. No puedo trabajar, es urgente. | Software y Aplicaciones (59.4%) | Alta (74.6%) |
| La impresora de la sala no imprime a doble cara. Puedo seguir trabajando sin problema, cuando podáis. | Hardware (32.3%) | Baja (99.1%) |
| La aplicación de contabilidad se queda congelada al abrir facturas. Me está retrasando el trabajo de hoy, a ver si lo podéis ver. | Software y Aplicaciones (59.8%) | Media (96.6%) |

Con «Fallo» se mostró el aviso del mínimo de diez caracteres y no se mostraron resultados.

![Clasificación de una incidencia de impresora en Edge](03_streamlit.png)

## Hallazgos y propuestas sin aplicar

- **Prioridad dudosa.** La petición de permisos indicaba que podía esperar. El modelo asignó Alta (41,8 %) frente a Baja (37,1 %). La interfaz muestra la clase con mayor probabilidad y la predicción directa confirma el resultado. No se ha aislado la causa lingüística. Propongo evaluar pares de frases con y sin negación, revisar ejemplos de entrenamiento y derivar a revisión humana los casos con poca diferencia entre las dos clases más probables.
- **Gráfico.** El eje horizontal numérico figura como «Categoría» y el vertical como «Probabilidad (%)». En src/app.py el gráfico horizontal invierte la orientación de las etiquetas indicadas. Propongo intercambiar los títulos en la llamada a st.bar_chart y verificar el resultado visualmente. Las cifras de las tarjetas coinciden con los modelos.
- **Documentación.** Añadir al README la versión de Python, los comandos anteriores y una advertencia de que entrenar sobrescribe los modelos versionados. En este equipo se pudo usar Git por su ruta completa.

Las dos primeras imágenes son capturas de la sesión de cmd.exe conectada a una terminal xterm.js en Edge. La tercera es una captura directa de la aplicación. No se modificó el código ni se hicieron commits o pushes.
