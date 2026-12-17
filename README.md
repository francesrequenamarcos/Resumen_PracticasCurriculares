# Estimación de fatiga muscular a partir de HD-EMG mediante Machine Learning y Deep Learning

**Autor:** Marcos Francés Requena — Universidad de Alicante 

Este repositorio contiene el pipeline completo de un proyecto de predicción de fatiga muscular a partir de señales electromiográficas de alta densidad (HD-EMG, 64 canales). El flujo va desde la señal cruda registrada en laboratorio hasta modelos de regresión clásicos, redes neuronales convolucionales (CNN) y un modelo fundacional tabular (TabFM), evaluados bajo dos esquemas de validación cruzada (interpeso e intersujeto).

Un informe de resultados completo, con tablas, gráficas y conclusiones, está incluido en [`Resumen_Resultados_Fatiga_HDEMG.pdf`](./Resumen_Resultados_Fatiga_HDEMG.pdf).

---

## Resumen del proyecto

El objetivo es estimar, a partir del espectrograma multicanal de la señal HD-EMG de un sujeto durante una contracción muscular hasta el fallo, un valor de **fatiga entre 0 y 1**. Se exploran dos definiciones de esta etiqueta (lineal por tiempo transcurrido, y fatiga percibida real medida con la app FATIGApp), varias configuraciones del espectrograma (tamaño de ventana STFT de 2500 a 6000 muestras, 50 % de solape), y tres familias de modelos:

- **Machine Learning clásico** sobre el espectrograma reducido con PCA (SVR, Random Forest, Extra Trees, XGBoost, Ridge, Lasso, ElasticNet, Decision Tree, Ensemble).
- **Deep Learning** con cuatro arquitecturas CNN (simple, residual, separable, con atención) entrenadas directamente sobre el espectrograma.
- **TabFM**, un modelo fundacional tabular de Google evaluado en modo zero-shot como referencia.

Todos los modelos se evalúan bajo dos esquemas de validación cruzada sin fuga de información: **interpeso** (generalización a una carga no vista) e **intersujeto** (generalización a un sujeto no visto).

## Estructura del repositorio

```
MarcosFrances_ML_&_DL/
├── preprocesamiento/
│   ├── preprocesamiento.ipynb          # Pipeline completo y documentado (etiqueta lineal)
│   ├── preprocesamiento_csvy.ipynb     # Versión reducida (etiqueta de fatiga percibida, FATIGApp)
│   └── script_preprocesamiento.py      # Versión CLI / .py del pipeline, reutilizable por lotes
├── ml/
│   ├── ml_ip_2500_50.ipynb             # ML, interpeso, ventana STFT 2500 muestras / 50% solape
│   ├── ml_ip_4000_50.ipynb             # ML, interpeso, ventana 4000
│   ├── ml_ip_4000_50_csvy.ipynb        # ML, interpeso, ventana 4000, etiqueta FATIGApp
│   ├── ml_ip_5000_50.ipynb             # ML, interpeso, ventana 5000
│   ├── ml_ip_6000_50.ipynb             # ML, interpeso, ventana 6000
│   ├── ml_ip_2500_50_csvy.ipynb        # ML, interpeso, ventana 2500, etiqueta FATIGApp
│   ├── ml_is_2500_50.ipynb             # ML, intersujeto (leave-one-subject-out), ventana 2500
│   ├── tabfm_ip_2500_50.ipynb          # TabFM, interpeso, ventana 2500
│   └── tabfm_ip_4000_50.ipynb          # TabFM, interpeso, ventana 4000
├── dl/
│   ├── dl_ip_2500_50.ipynb             # CNNs, interpeso, ventana 2500
│   ├── dl_ip_4000_50.ipynb             # CNNs, interpeso, ventana 4000
│   ├── dl_ip_2500_50_csvy.ipynb        # CNNs, interpeso, ventana 2500, etiqueta FATIGApp
│   └── dl_is_2500_50.ipynb             # CNNs, intersujeto, ventana 2500
├── recortes_de_senal.txt               # Tabla de corrección manual del retardo del trigger por sujeto/sesión
├── FATIGApp_Export_15-07-2026.csv      # Export de la app de tapping usada para la etiqueta "csvy" y metadatos de sujetos
├── Resumen_Resultados_Fatiga_HDEMG.pdf # Informe completo de resultados (todas las configuraciones)
└── requirements.txt                    # Dependencias exportadas con `uv export --format requirements-txt`
```

### Nomenclatura de los notebooks

Los notebooks de `ml/` y `dl/` siguen el patrón:

```
<familia>_<esquema>_<ventana_stft>_<solape>[_csvy].ipynb
```

- **familia**: `ml` (modelos clásicos), `dl` (CNNs), `tabfm` (Tabular Foundation Model).
- **esquema**: `ip` (interpeso / leave-one-weight-out) o `is` (intersujeto / leave-one-subject-out).
- **ventana_stft**: tamaño de ventana del espectrograma STFT en muestras (2500, 4000, 5000, 6000).
- **solape**: porcentaje de solape entre ventanas STFT consecutivas (siempre 50 en este repositorio).
- **`_csvy`** (opcional): indica que se usa la etiqueta de fatiga percibida real (FATIGApp) en lugar de la etiqueta lineal por tiempo.

## Pipeline de datos

```
CSV crudo HD-EMG (64 canales + AUX)
        │
        ▼
  preprocesamiento/  ──►  .npz (X: espectrograma multicanal, y: etiqueta de fatiga)
        │
        ├──► ml/     ──►  PCA + modelos de regresión clásicos
        ├──► dl/     ──►  CNNs (PyTorch) sobre el espectrograma completo
        └──► ml/tabfm_*  ──►  TabFM (zero-shot)
```

Cada fichero `.npz` generado por el preprocesamiento corresponde a **una repetición completa** (un sujeto + una carga) y contiene:

- `X`: espectrograma multicanal, forma `(frecuencia, ventana_temporal, 64 canales)`.
- `y`: etiqueta de fatiga por ventana temporal, en `[0, 1]`.
- metadatos del sujeto (peso, sexo, altura, perímetro de brazo, lateralidad, lesiones), guardados junto al array.

## Preprocesamiento de la señal HD-EMG

Implementado en `preprocesamiento/script_preprocesamiento.py` (versión CLI reutilizable) y documentado paso a paso en `preprocesamiento/preprocesamiento.ipynb`. Existe además una versión simplificada, `preprocesamiento_csvy.ipynb`, centrada únicamente en generar la etiqueta de fatiga percibida.

Cada contracción se registra a **f<sub>s</sub> = 2000 Hz** con un array de 64 canales EMG más un canal AUX (trigger). Los pasos del pipeline son:

| Paso | Descripción |
|---|---|
| **Carga** | CSV con cabecera de 4 filas, separador `;`, decimal `,`; 64 canales EMG + canal AUX. Se interpolan linealmente los NaN antes de filtrar (un NaN sin corregir se propaga a todo el canal al pasar por un filtro IIR). |
| **Recorte por trigger** | El canal AUX se binariza con un umbral automático (punto medio entre máximo y mínimo) y se detectan los flancos para descartar el reposo previo y posterior a la contracción. |
| **Corrección del retardo del trigger final** | En algunas grabaciones el trigger final se dispara varios segundos después del fin real de la contracción. Se corrige con la tabla externa `recortes_de_senal.txt` (`ID sujeto \| Sesión \| Tiempo (s)`), indexada por sujeto y sesión (carga), inferidos del nombre del fichero (p. ej. `S007_8.csv` → sujeto 7, sesión/carga 8 kg). |
| **Filtro pasa banda 8–500 Hz** | Butterworth de orden 4 en forma **SOS** (secciones de segundo orden, numéricamente más estable que los coeficientes BA para órdenes altos), aplicado de forma independiente a cada uno de los 64 canales y a la señal global. |
| **Rectificado + envolvente** | Rectificado (`\|x\|`) y media móvil centrada de `W = 500` muestras (`T = 0.25 s`). **Importante:** la envolvente alimenta la normalización MVC y los gráficos de amplitud, pero **no** se aplica a la señal filtrada usada para las características espectrales — esa señal conserva el contenido en frecuencia intacto. |
| **Normalización por MVC** | Cada canal se divide por el pico de su propia envolvente en la contracción voluntaria máxima (MVC) del mismo sujeto y carga, expresando la amplitud como fracción de la activación máxima de ese músculo. |
| **Indicadores clásicos de fatiga** | Frecuencia media (MNF) por ventanas y FFT global, calculados como referencia/diagnóstico y para validar la etiqueta en la versión `csvy`. |
| **Espectrograma (STFT) multicanal** | FFT sobre ventanas solapadas (tamaño configurable: 2500–6000 muestras, 50 % de solape) aplicada a cada uno de los 64 canales por separado, apiladas en un array 3D `X = [Frecuencia, Tiempo, Canales]`. |

### Dos formas de definir la etiqueta `y`

- **Versión "normal" (lineal por tiempo):** `y(t) = t / t_total ∈ [0, 1]`. Asume que la fatiga crece linealmente desde el inicio (0) hasta el fallo muscular (1). Es un proxy indirecto, pero disponible al 100 % de las ventanas.
- **Versión `csvy` (fatiga percibida real):** `y(t) = interp(t, {t_i}, {taps_i / max(taps)})`, usando el ritmo de tapping real registrado por **FATIGApp** durante la prueba (columna `TotalTaps` / `AngleLog` de `FATIGApp_Export_15-07-2026.csv`), que se ralentiza a medida que el sujeto se fatiga.

## Modelos de Machine Learning

Notebooks en `ml/` (excepto los `tabfm_*`). Esquema común a todas las configuraciones:

- **Reducción de dimensionalidad**: PCA con `N_PCA_COMPONENTS = 100`, SVD aleatorizado, ajustado **solo** con el conjunto de entrenamiento (sin fuga de información).
- **Modelos evaluados**: Lasso, Ridge, ElasticNet, SVR, Decision Tree, Random Forest, Extra Trees, XGBoost, y un Ensemble combinando los anteriores.
- **Búsqueda de hiperparámetros**: `RandomizedSearchCV` con validación interna `GroupKFold` de 5 folds (`CV_FOLDS_INTERNO = 5`), agrupada por carga, dentro de cada partición de entrenamiento.
- **Métricas**: MAE, MSE/RMSE, R², correlación de Pearson, y accuracy con tolerancia del 10 % (`TOLERANCIA = 0.1`).
- **Salida**: modelos serializados con `joblib`, y dos CSV incrementales por configuración — resultados agregados por fold y predicciones individuales — guardados en `./resultados_ml_<config>/`.

## Modelos de Deep Learning (CNN)

Notebooks en `dl/`, implementados en **PyTorch**, entrenados directamente sobre el espectrograma multicanal completo (sin PCA).

- **Cuatro arquitecturas**: CNN simple, CNN residual, CNN separable (depthwise-separable), y CNN con atención (squeeze-and-excitation).
- **Búsqueda de hiperparámetros**: `ParameterGrid` de scikit-learn sobre `learning rate` (`1e-3`, `5e-4`) y `dropout` (`0.3`, `0.5`) en cada fold, con selección del mejor modelo por early stopping sobre el conjunto de validación (paciencia `PACIENCIA = 10`, `MIN_DELTA = 1e-4`).
- **Ventaneo temporal**: cada repetición se trocea en ventanas de `TAM_VENTANA = 64` pasos temporales con `STRIDE = 16`.
- **Data augmentation** (solo en entrenamiento): ruido gaussiano (`RUIDO_GAUSSIANO_STD = 0.05`) y SpecAugment (máscaras de frecuencia/tiempo, `PROB_MASCARA = 0.5`, anchura máxima `MAX_FRAC_MASCARA = 0.15`).
- **Robustez de entrenamiento**:
  - Reintentos automáticos ante `OutOfMemoryError` de GPU, reduciendo el batch size (`MAX_REINTENTOS_OOM = 2`, `FACTOR_REDUCCION_BATCH = 2`); `BATCH_SIZE` por defecto 128 en el notebook interpeso 2500, ajustado a 32 en configuraciones donde 64 producía OOM.
  - Límites explícitos de concurrencia en el `DataLoader` (`NUM_WORKERS_LOADER = 0`; el dataset completo se mantiene en RAM y los loaders se recrean por fold en vez de delegar el paralelismo a un gestor externo).
  - Monitorización de memoria RAM y GPU en cada fold/combinación (`log_memoria`, `log_memoria_gpu`, `liberar_memoria_gpu`).
- **Ensembles**: `ensemble_simple` (media) y `ensemble_ponderado` (ponderado por MSE de validación), evaluados junto al resto de modelos.
- **Logging**: cada ejecución se identifica con un `RUN_ID` (timestamp) y guarda modelos/resultados en un directorio propio (`./resultados_dl_<config>/modelos_guardados/<RUN_ID>/`), con CSV incrementales de resultados y predicciones.
- **Visualización**: gráficas interactivas con Plotly y un bloque adicional en Matplotlib alineado con el notebook de ML — heatmap de MAE por modelo/carga (o sujeto), boxplot de errores, accuracy vs. tolerancia, y análisis de residuos del mejor modelo.

### Dataset PyTorch (`EMGFatigaDataset`)

Carga todos los `.npz` de un directorio en memoria, normaliza cada fichero en escala log10 (media/std por fichero) y trocea cada repetición en ventanas solapadas. El índice interno (`self.indices`) referencia la posición real dentro de `self.archivos_X`, no la posición de enumeración de los ficheros en disco — evita un desalineamiento (y el consiguiente `IndexError`) cuando algún fichero se descarta por ser más corto que `TAM_VENTANA`.

## TabFM (Tabular Foundation Model)

Notebooks `ml/tabfm_ip_2500_50.ipynb` y `ml/tabfm_ip_4000_50.ipynb`. Evalúan [TabFM de Google](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/), un modelo fundacional preentrenado para datos tabulares, en modo **zero-shot** (sin entrenamiento específico) sobre el mismo esquema interpeso, como referencia frente a los modelos clásicos y las CNNs. De momento solo se ha evaluado en el esquema interpeso con la etiqueta lineal; queda pendiente probarlo en intersujeto y con la etiqueta `csvy`.

## Esquemas de validación

| Esquema | Rotación en cada fold | Pregunta que responde |
|---|---|---|
| **Interpeso** (`ip`) | La carga de test rota (4/6/8/10 kg); el resto de cargas del mismo conjunto de sujetos entrena. Una carga adicional rota como validación interna. | ¿Generaliza el modelo a una carga no vista, con sujetos ya conocidos? |
| **Intersujeto** (`is`) | El sujeto de test rota (*leave-one-subject-out*); otro sujeto rota como validación; el resto entrena. | ¿Generaliza el modelo a un sujeto completamente nuevo? |

En ambos esquemas la normalización (z-score / PCA) se ajusta **únicamente** con estadísticas del conjunto de entrenamiento, evitando fuga de información hacia el test.

## Resultados principales

Resumen extraído de `Resumen_Resultados_Fatiga_HDEMG.pdf` (comparativa global entre configuraciones; ver el PDF para el detalle completo por modelo y fold):

| Configuración | Mejor modelo | MAE | R² | Pearson r | Accuracy (%, tol. 10%) |
|---|---|---|---|---|---|
| Interpeso 4000 (Deep Learning) | CNN Residual | 0.159 | 0.017 | 0.423 | 35.6 |
| Interpeso 2500 (Deep Learning) | CNN Residual | 0.178 | 0.075 | 0.483 | 32.2 |
| Interpeso 4000 (TabFM, zero-shot) | TabFM | 0.182 | 0.312 | 0.669 | 37.6 |
| Interpeso 2500 | Lasso | 0.184 | 0.364 | 0.663 | 33.1 |
| Interpeso 4000 | Extra Trees | 0.184 | 0.384 | 0.692 | 30.4 |
| Interpeso 5000 | Lasso | 0.186 | 0.339 | 0.677 | 32.2 |
| Interpeso 6000 | Extra Trees | 0.186 | 0.372 | 0.690 | 30.6 |
| Interpeso 4000 (Deep Learning, csvy) | CNN Atención | 0.188 | 0.006 | 0.320 | 29.7 |
| Interpeso 2500 (TabFM, zero-shot) | TabFM | 0.197 | 0.202 | 0.630 | 35.2 |
| Intersujeto 2500 | Extra Trees | 0.204 | 0.243 | 0.668 | 28.0 |
| Interpeso 4000 (csvy) | Ridge | 0.214 | 0.088 | 0.361 | 24.5 |

**Conclusiones:**

1. El tamaño de ventana del espectrograma (2500–6000 muestras) apenas influye en el rendimiento dentro del esquema interpeso con etiqueta lineal (MAE ≈ 0.18–0.19, R² ≈ 0.33–0.39). Los modelos lineales regularizados (Lasso/Ridge/ElasticNet) y Extra Trees son los más competitivos; Decision Tree es sistemáticamente el peor.
2. La validación **intersujeto** es notablemente más difícil que la interpeso (MAE ~0.20 vs. ~0.18, R² cae a ~0.24, con mucha más variabilidad entre folds), lo que sugiere un componente del patrón EMG-fatiga específico de cada sujeto que los modelos actuales no generalizan bien.
3. La etiqueta de **fatiga percibida real** (`csvy`) es mucho más difícil de predecir que la lineal por tiempo (R² cae de ~0.35 a ~0.09 con modelos clásicos, y a ~0.01 con Deep Learning). El espectrograma EMG, con el preprocesamiento actual, parece capturar mejor un proxy temporal que la fatiga percibida real.
4. **TabFM**, sin entrenamiento específico, es competitivo en ventana 4000 (MAE casi igual al mejor modelo clásico) pero queda por detrás en ventana 2500. No probado aún en intersujeto ni con `csvy`.
5. **Deep Learning** no mejora a los modelos clásicos con PCA: el MAE es comparable o algo mejor, pero el R² es mucho más bajo y con alta variabilidad entre folds — indicio de que las CNNs predicen cerca de la media. CNN Residual es consistentemente la arquitectura más fuerte de las cuatro.

## Instalación

Las dependencias están exportadas con [`uv`](https://docs.astral.sh/uv/) en `requirements.txt` (incluye hashes, por lo que se recomienda instalar también con `uv` o con `pip` + `--require-hashes`):

```bash
# Opción recomendada (uv)
uv pip install -r requirements.txt

# Alternativa con pip
pip install -r requirements.txt
```

Dependencias principales: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `torch` (con soporte CUDA para las notebooks de `dl/`), `matplotlib`, `plotly`, `biosppy`, `neurokit2`, `h5py`, `ray`, `pyarrow`.

## Uso

### 1. Preprocesar la señal cruda

Por lotes desde línea de comandos:

```bash
python preprocesamiento/script_preprocesamiento.py \
  --fichero ./S001/S001_10.csv \
  --ruta_mvc ./S001/S001_10_MVC.csv \
  --out_dir ./resultados_preprocesamiento_4000_50 \
  --nperseg 4000 \
  --tabla_recortes recortes_de_senal.txt \
  --subject_id S001 --weight_kg 10 --sex Female
```

Parámetros más relevantes (ver `--help` para la lista completa): `--fs` (2000 Hz por defecto), `--f_low`/`--f_high` (8/500 Hz), `--orden` (filtro, 4), `--ventana_fmm` (envolvente, 500 muestras), `--nperseg` (tamaño de ventana STFT), `--tabla_recortes` (corrección automática del retardo de trigger por sujeto/sesión).

También puede ejecutarse paso a paso y con las gráficas exploratorias en `preprocesamiento/preprocesamiento.ipynb` (versión completa) o `preprocesamiento/preprocesamiento_csvy.ipynb` (versión reducida, centrada en la etiqueta FATIGApp).

### 2. Entrenar y evaluar modelos

Cada notebook de `ml/` y `dl/` es autocontenido: apunta `DIR_NPZ` al directorio de salida del preprocesamiento correspondiente y ejecuta las celdas en orden. Los resultados (CSV de métricas, CSV de predicciones, modelos serializados y gráficas) se guardan automáticamente en `./resultados_<familia>_<config>/`.

## Datos de entrada

- **`recortes_de_senal.txt`**: tabla de corrección manual del retardo del trigger final, con columnas `ID sujeto | Sesión | Tiempo (s)`, usada por `cargar_tabla_recortes()` en el preprocesamiento.
- **`FATIGApp_Export_15-07-2026.csv`**: export de la app FATIGApp usada durante las pruebas, con una fila por sujeto/sesión/carga. Incluye el log de tapping (`TotalTaps`, `AngleLog`) usado para construir la etiqueta `csvy`, y metadatos del sujeto (peso corporal, fecha de nacimiento, sexo, altura, perímetro de brazo, lesiones, lateralidad).
- **Ficheros `.npz` de entrada a `ml/`/`dl/`**: generados por el preprocesamiento, siguen la convención de nombre `S<sujeto>_<carga>.npz` (p. ej. `S007_8.npz` = sujeto 7, carga 8 kg), de la que se extraen sujeto y carga por expresión regular en los notebooks de entrenamiento.
