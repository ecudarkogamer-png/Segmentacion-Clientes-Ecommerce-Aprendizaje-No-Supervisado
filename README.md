# Segmentación de Clientes y Detección de Anomalías en E-Commerce mediante Aprendizaje No Supervisado

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ecudarkogamer-png/Segmentacion-Clientes-Ecommerce-Aprendizaje-No-Supervisado/blob/main/Tarea_No_Supervisado_Clientes_Ecommerce.ipynb)

- **Video demostrativo (pantalla + cámara en vivo):** [Ver / descargar Video_Demostrativo_Aprendizaje_No_Supervisado.mp4](https://github.com/ecudarkogamer-png/Segmentacion-Clientes-Ecommerce-Aprendizaje-No-Supervisado/blob/main/video/Video_Demostrativo_Aprendizaje_No_Supervisado.mp4)

- **Estudiante:** Olmer Mateo Armijos Coronel (Cód. 7604)
- **Institución:** Escuela Superior Politécnica de Chimborazo (ESPOCH) · Carrera de Software (7mo Semestre)
- **Asignatura:** Base de Conocimiento · **Docente:** Ing. Isaac Torres
- **Fecha:** 19 de diciembre de 2026

## Descripción
Flujo completo de **aprendizaje no supervisado** para una plataforma de comercio electrónico sin etiquetas previas. Se construyó un dataset original y coherente de **500 clientes** (`dataset_clientes_ecommerce.csv`) con 4 arquetipos principales (con ruido realista y solapamiento en ticket/recencia) más perfiles atípicos/anómalos. Incluye análisis exploratorio (detección y winsorización selectiva de atípicos, *pair plot* y análisis de escalas), **K-Means** (`k = 2..12`, codo + Silhouette, demostración obligatoria sin estandarizar vs. estandarizado, heatmap de centroides en escala original y PCA 2D), **DBSCAN** con 4 combinaciones de `(eps, min_samples)` para detección de anomalías y caracterización ejecutiva de los 4 segmentos de negocio.

## Resultados principales (`N = 500` clientes, 9 features numéricas)

### Selección de `k` y demostración de estandarización (K-Means)
| Configuración K-Means (`k = 4`) | Silhouette (espacio estandarizado 9D) | Silhouette (espacio bruto) | Inercia | ARI vs. referencia |
| :--- | :---: | :---: | :---: | :---: |
| **CON `StandardScaler` (óptimo)** | **0,5272** | 0,2951 | 962,51 | 1,0000 |
| SIN estandarizar (escala bruta) | 0,2712 | 0,4705 | 1 695 846,54 | 0,5670 |

- **PCA 2D:** explica **78,68 %** de la varianza acumulada (`PC1 = 56,00 %`, `PC2 = 22,68 %`).
- **DBSCAN óptimo (`eps = 1,35`, `min_samples = 8`):** recupera los **4 clusters naturales** (`ARI = 1,0000` sobre los 489 clientes núcleo; `ARI = 0,9705` global; `Silhouette = 0,5507` sin ruido) y aísla **11 clientes anómalos (`-1`, 2,20 %)** que K-Means asignó a la fuerza (entre ellos `CLI_0065` con perfil de posible fraude de devoluciones y `CLI_0052` con perfil de posible bot/scraper).

### Segmentos descubiertos (K-Means, `k = 4`)
| Segmento | Clientes (%) | Frec./mes | Ticket (USD) | Recencia (d) | Categorías | % Desc. | Devol./año | Horas/sem | Reviews | Abandono |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0: Leal Premium** | 120 (24,0 %) | 13,95 | 337,97 | 23,84 | 11,93 | 0,12 | 0,87 | 16,11 | 35,27 | 0,14 |
| **C1: Regular Cotidiano** | 139 (27,8 %) | 6,75 | 125,24 | 42,80 | 6,95 | 0,32 | 1,56 | 7,71 | 13,77 | 0,30 |
| **C2: Cazador de Ofertas** | 134 (26,8 %) | 3,60 | 111,64 | 52,97 | 4,66 | 0,82 | 5,06 | 20,45 | 7,64 | 0,73 |
| **C3: Inactivo / En Riesgo** | 107 (21,4 %) | 1,82 | 103,71 | 260,83 | 2,38 | 0,36 | 2,20 | 2,90 | 3,04 | 0,80 |

## Estructura del repositorio
- `Tarea_No_Supervisado_Clientes_Ecommerce.ipynb`: Notebook principal autocontenido (compatible con GitHub, VS Code y Google Colab), ejecutado de inicio a fin con `0` errores y gráficos embebidos.
- `generar_y_segmentar.py`: Script Python reproducible que genera el dataset, ejecuta todo el análisis, produce las 6 figuras en alta resolución y exporta `resultados_experimentos.json`.
- `dataset_clientes_ecommerce.csv`: Dataset original de 500 clientes y 10 columnas (`cliente_id` + 9 variables obligatorias).
- `figuras/`: Las 6 visualizaciones requeridas (`fig_01_pairplot.png` a `fig_06_pca_dbscan.png`).
- `video/Video_Demostrativo_Aprendizaje_No_Supervisado.mp4`: Video demostrativo sincronizado con cámara y ejecución en vivo del notebook.
- `requirements.txt`: Dependencias mínimas (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).

## Ejecución rápida
```bash
pip install -r requirements.txt
python generar_y_segmentar.py
```
O abrir directamente en Google Colab desde el botón superior.
