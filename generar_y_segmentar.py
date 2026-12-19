"""
Tarea Complementaria - Aprendizaje No Supervisado (Base de Conocimiento)
Segmentación de clientes y detección de anomalías en e-commerce.
Autor: Olmer Mateo Armijos Coronel · ESPOCH · Ingeniería de Software (7mo Semestre)

Este script:
1. Genera un dataset original y coherente de 500 clientes de e-commerce con 4 arquetipos
   principales (con ruido realista) más perfiles atípicos/anómalos (dataset_clientes_ecommerce.csv).
2. Ejecuta el EDA completo: detección y winsorización controlada de atípicos extremos (IQR/Z-score),
   pair plot de las 9 variables numéricas y verificación estadística de escalas.
3. Aplica K-Means (k=2..12) con método del codo y Silhouette Score, demuestra el impacto de
   estandarizar vs no estandarizar, entrena el modelo óptimo (k=4), genera heatmap de centroides
   en escala original y visualización PCA 2D con varianza explicada.
4. Evalúa DBSCAN con 4 combinaciones de (eps, min_samples), grafica clusters y anomalías en PCA 2D
   y compara cuantitativamente DBSCAN vs K-Means (ARI y tabla de contingencia).
5. Caracteriza los 4 segmentos de negocio con medias exactas y exporta todo a resultados_experimentos.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuración global y rutas
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = BASE_DIR / "dataset_clientes_ecommerce.csv"
JSON_PATH = BASE_DIR / "resultados_experimentos.json"

RANDOM_STATE = 42
N_TOTAL = 500

FEATURES = [
    "frecuencia_compras_mes",
    "ticket_promedio_usd",
    "dias_desde_ultima_compra",
    "num_categorias_distintas",
    "porcentaje_compras_con_descuento",
    "num_devoluciones_año",
    "horas_navegacion_semana",
    "num_reviews_escritos",
    "tasa_abandono_carrito",
]

ETIQUETAS_CORTAS = {
    "frecuencia_compras_mes": "Frec./mes",
    "ticket_promedio_usd": "Ticket (USD)",
    "dias_desde_ultima_compra": "Recencia (d)",
    "num_categorias_distintas": "Categorías",
    "porcentaje_compras_con_descuento": "% Descuento",
    "num_devoluciones_año": "Devol./año",
    "horas_navegacion_semana": "Horas/sem",
    "num_reviews_escritos": "Reviews",
    "tasa_abandono_carrito": "Abandono",
}

ETIQUETAS_HEATMAP = {
    "frecuencia_compras_mes": "Frecuencia compras/mes",
    "ticket_promedio_usd": "Ticket promedio (USD)",
    "dias_desde_ultima_compra": "Días desde última compra",
    "num_categorias_distintas": "Categorías distintas",
    "porcentaje_compras_con_descuento": "% compras con descuento",
    "num_devoluciones_año": "Devoluciones por año",
    "horas_navegacion_semana": "Horas navegación/semana",
    "num_reviews_escritos": "Reviews escritos",
    "tasa_abandono_carrito": "Tasa abandono carrito",
}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
})


# ---------------------------------------------------------------------------
# 1. Generación del dataset de 500 clientes (4 arquetipos + atípicos/anómalos)
# ---------------------------------------------------------------------------
def _muestrear_bloque(rng: np.random.Generator, n: int, specs: Dict[str, tuple]) -> pd.DataFrame:
    data: Dict[str, np.ndarray] = {}
    for col, (mu, sd, lo, hi, dec) in specs.items():
        vals = np.clip(rng.normal(loc=mu, scale=sd, size=n), lo, hi)
        if dec == 0:
            data[col] = np.round(vals).astype(int)
        else:
            data[col] = np.round(vals, dec)
    return pd.DataFrame(data)


def generar_dataset_ecommerce(seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Arquetipo 1: Cliente Leal Premium (n = 118)
    df_premium = _muestrear_bloque(rng, 118, {
        "frecuencia_compras_mes": (14.2, 2.5, 0.5, 20.0, 2),
        "ticket_promedio_usd": (335.0, 62.0, 5.0, 500.0, 2),
        "dias_desde_ultima_compra": (20.0, 15.0, 1, 365, 0),
        "num_categorias_distintas": (12.0, 2.0, 1, 15, 0),
        "porcentaje_compras_con_descuento": (0.12, 0.08, 0.0, 1.0, 3),
        "num_devoluciones_año": (0.9, 0.9, 0, 10, 0),
        "horas_navegacion_semana": (16.2, 3.6, 0.5, 30.0, 2),
        "num_reviews_escritos": (35.0, 7.2, 0, 50, 0),
        "tasa_abandono_carrito": (0.14, 0.08, 0.0, 1.0, 3),
    })

    # Arquetipo 2: Cazador de Ofertas (n = 130) — solapa en ticket/recencia con Regular
    df_ofertas = _muestrear_bloque(rng, 130, {
        "frecuencia_compras_mes": (3.3, 1.5, 0.5, 20.0, 2),
        "ticket_promedio_usd": (108.0, 44.0, 5.0, 500.0, 2),
        "dias_desde_ultima_compra": (50.0, 26.0, 1, 365, 0),
        "num_categorias_distintas": (4.9, 1.9, 1, 15, 0),
        "porcentaje_compras_con_descuento": (0.84, 0.09, 0.0, 1.0, 3),
        "num_devoluciones_año": (5.1, 1.6, 0, 10, 0),
        "horas_navegacion_semana": (21.5, 3.8, 0.5, 30.0, 2),
        "num_reviews_escritos": (7.2, 4.2, 0, 50, 0),
        "tasa_abandono_carrito": (0.72, 0.10, 0.0, 1.0, 3),
    })

    # Arquetipo 3: Comprador Regular Cotidiano (n = 138)
    df_regular = _muestrear_bloque(rng, 138, {
        "frecuencia_compras_mes": (6.6, 1.9, 0.5, 20.0, 2),
        "ticket_promedio_usd": (130.0, 46.0, 5.0, 500.0, 2),
        "dias_desde_ultima_compra": (40.0, 22.0, 1, 365, 0),
        "num_categorias_distintas": (6.9, 1.9, 1, 15, 0),
        "porcentaje_compras_con_descuento": (0.31, 0.11, 0.0, 1.0, 3),
        "num_devoluciones_año": (1.5, 1.0, 0, 10, 0),
        "horas_navegacion_semana": (7.6, 2.7, 0.5, 30.0, 2),
        "num_reviews_escritos": (13.2, 4.8, 0, 50, 0),
        "tasa_abandono_carrito": (0.31, 0.10, 0.0, 1.0, 3),
    })

    # Arquetipo 4: Cliente Inactivo / En Riesgo de Abandono (n = 104)
    df_inactivo = _muestrear_bloque(rng, 104, {
        "frecuencia_compras_mes": (1.4, 0.8, 0.5, 20.0, 2),
        "ticket_promedio_usd": (94.0, 42.0, 5.0, 500.0, 2),
        "dias_desde_ultima_compra": (260.0, 52.0, 1, 365, 0),
        "num_categorias_distintas": (2.3, 1.3, 1, 15, 0),
        "porcentaje_compras_con_descuento": (0.38, 0.14, 0.0, 1.0, 3),
        "num_devoluciones_año": (2.1, 1.2, 0, 10, 0),
        "horas_navegacion_semana": (2.6, 1.6, 0.5, 30.0, 2),
        "num_reviews_escritos": (2.3, 2.1, 0, 50, 0),
        "tasa_abandono_carrito": (0.81, 0.10, 0.0, 1.0, 3),
    })

    # 10 perfiles extremos/anómalos dispersos (3 extremos univariados severos + 7 anomalías multivariadas)
    df_anomalias_disp = pd.DataFrame([
        # 3 extremos univariados severos (detectables por |Z|>3 en EDA)
        {"frecuencia_compras_mes": 19.8, "ticket_promedio_usd": 496.0, "dias_desde_ultima_compra": 2,   "num_categorias_distintas": 15, "porcentaje_compras_con_descuento": 0.04, "num_devoluciones_año": 0,  "horas_navegacion_semana": 29.6, "num_reviews_escritos": 50, "tasa_abandono_carrito": 0.03},
        {"frecuencia_compras_mes": 19.3, "ticket_promedio_usd": 488.0, "dias_desde_ultima_compra": 355, "num_categorias_distintas": 1,  "porcentaje_compras_con_descuento": 0.96, "num_devoluciones_año": 10, "horas_navegacion_semana": 0.7,  "num_reviews_escritos": 0,  "tasa_abandono_carrito": 0.98},
        {"frecuencia_compras_mes": 18.9, "ticket_promedio_usd": 14.0,  "dias_desde_ultima_compra": 4,   "num_categorias_distintas": 15, "porcentaje_compras_con_descuento": 0.97, "num_devoluciones_año": 10, "horas_navegacion_semana": 29.2, "num_reviews_escritos": 49, "tasa_abandono_carrito": 0.94},
        # 7 anomalías multivariadas (posible fraude devoluciones, bot/scraper, ballena inactiva, spam reseñas, revendedor errático)
        {"frecuencia_compras_mes": 14.8, "ticket_promedio_usd": 430.0, "dias_desde_ultima_compra": 9,   "num_categorias_distintas": 2,  "porcentaje_compras_con_descuento": 0.92, "num_devoluciones_año": 10, "horas_navegacion_semana": 4.2,  "num_reviews_escritos": 0,  "tasa_abandono_carrito": 0.85},
        {"frecuencia_compras_mes": 0.6,  "ticket_promedio_usd": 295.0, "dias_desde_ultima_compra": 340, "num_categorias_distintas": 15, "porcentaje_compras_con_descuento": 0.08, "num_devoluciones_año": 0,  "horas_navegacion_semana": 28.8, "num_reviews_escritos": 0,  "tasa_abandono_carrito": 0.97},
        {"frecuencia_compras_mes": 0.7,  "ticket_promedio_usd": 470.0, "dias_desde_ultima_compra": 348, "num_categorias_distintas": 12, "porcentaje_compras_con_descuento": 0.05, "num_devoluciones_año": 1,  "horas_navegacion_semana": 1.2,  "num_reviews_escritos": 40, "tasa_abandono_carrito": 0.08},
        {"frecuencia_compras_mes": 0.8,  "ticket_promedio_usd": 18.0,  "dias_desde_ultima_compra": 12,  "num_categorias_distintas": 14, "porcentaje_compras_con_descuento": 0.95, "num_devoluciones_año": 0,  "horas_navegacion_semana": 1.4,  "num_reviews_escritos": 48, "tasa_abandono_carrito": 0.09},
        {"frecuencia_compras_mes": 16.5, "ticket_promedio_usd": 445.0, "dias_desde_ultima_compra": 230, "num_categorias_distintas": 2,  "porcentaje_compras_con_descuento": 0.86, "num_devoluciones_año": 9,  "horas_navegacion_semana": 25.4, "num_reviews_escritos": 1,  "tasa_abandono_carrito": 0.90},
        {"frecuencia_compras_mes": 17.5, "ticket_promedio_usd": 24.0,  "dias_desde_ultima_compra": 290, "num_categorias_distintas": 1,  "porcentaje_compras_con_descuento": 0.07, "num_devoluciones_año": 9,  "horas_navegacion_semana": 2.1,  "num_reviews_escritos": 43, "tasa_abandono_carrito": 0.88},
        {"frecuencia_compras_mes": 2.0,  "ticket_promedio_usd": 435.0, "dias_desde_ultima_compra": 15,  "num_categorias_distintas": 1,  "porcentaje_compras_con_descuento": 0.08, "num_devoluciones_año": 10, "horas_navegacion_semana": 27.1, "num_reviews_escritos": 47, "tasa_abandono_carrito": 0.87},
    ])

    df_all = pd.concat(
        [df_premium, df_ofertas, df_regular, df_inactivo, df_anomalias_disp],
        ignore_index=True,
    )

    # Barajar orden para que no haya bloques contiguos por arquetipo
    perm = rng.permutation(len(df_all))
    df_all = df_all.iloc[perm].reset_index(drop=True)
    df_all.insert(0, "cliente_id", [f"CLI_{i + 1:04d}" for i in range(len(df_all))])

    # Validaciones estrictas de integridad y rangos obligatorios
    assert len(df_all) == N_TOTAL and len(df_all) >= 400
    assert df_all.isna().sum().sum() == 0
    assert df_all["cliente_id"].is_unique
    assert df_all["frecuencia_compras_mes"].between(0.5, 20.0).all()
    assert df_all["ticket_promedio_usd"].between(5.0, 500.0).all()
    assert df_all["dias_desde_ultima_compra"].between(1, 365).all()
    assert df_all["num_categorias_distintas"].between(1, 15).all()
    assert df_all["porcentaje_compras_con_descuento"].between(0.0, 1.0).all()
    assert df_all["num_devoluciones_año"].between(0, 10).all()
    assert df_all["horas_navegacion_semana"].between(0.5, 30.0).all()
    assert df_all["num_reviews_escritos"].between(0, 50).all()
    assert df_all["tasa_abandono_carrito"].between(0.0, 1.0).all()

    return df_all


# ---------------------------------------------------------------------------
# 2. EDA: detección y winsorización de atípicos, pair plot y escalas
# ---------------------------------------------------------------------------
def ejecutar_eda(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    # Paso 1: Detección de atípicos univariados por IQR (1.5x y 3.0x) y |Z| > 3
    diagnostico_outliers: Dict[str, Dict[str, Any]] = {}
    df_tratado = df.copy()
    total_winsorizados = 0

    for col in FEATURES:
        s = df[col]
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lim_inf_15, lim_sup_15 = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        lim_inf_30, lim_sup_30 = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        z_scores = (s - s.mean()) / s.std(ddof=0)

        n_iqr15 = int(((s < lim_inf_15) | (s > lim_sup_15)).sum())
        n_iqr30 = int(((s < lim_inf_30) | (s > lim_sup_30)).sum())
        n_z3 = int((z_scores.abs() > 3.0).sum())

        # Winsorización suave P1-P99 únicamente sobre variables con atípicos extremos (|Z| > 3),
        # evitando recortar colas bimodales legítimas de negocio (p. ej. recencia de clientes inactivos).
        p01, p99 = float(s.quantile(0.01)), float(s.quantile(0.99))
        n_aj = 0
        if n_z3 > 0:
            antes = df_tratado[col].copy()
            clipped = antes.clip(lower=p01, upper=p99)
            if pd.api.types.is_integer_dtype(antes):
                clipped = np.round(clipped).astype(int)
            else:
                clipped = np.round(clipped, 3)
            n_aj = int((clipped != antes).sum())
            df_tratado[col] = clipped
            total_winsorizados += n_aj

        diagnostico_outliers[col] = {
            "iqr_15_count": n_iqr15,
            "iqr_30_count": n_iqr30,
            "zscore_gt3_count": n_z3,
            "p01": round(p01, 3),
            "p99": round(p99, 3),
            "winsorizados": n_aj,
            "min_orig": round(float(s.min()), 3),
            "max_orig": round(float(s.max()), 3),
            "min_trat": round(float(df_tratado[col].min()), 3),
            "max_trat": round(float(df_tratado[col].max()), 3),
        }

    # Paso 2: Pair plot (scatter matrix) de las 9 variables numéricas
    df_pair = df_tratado[FEATURES].rename(columns=ETIQUETAS_CORTAS)
    g = sns.pairplot(
        df_pair,
        diag_kind="kde",
        height=1.55,
        aspect=1.0,
        plot_kws={"alpha": 0.48, "s": 14, "color": "#1D4ED8", "edgecolor": "none"},
        diag_kws={"color": "#1E3A8A", "fill": True, "alpha": 0.35, "linewidth": 1.3},
    )
    for ax in g.axes.flatten():
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=8.0)
        ax.xaxis.label.set_size(9.5)
        ax.yaxis.label.set_size(9.5)
    g.fig.suptitle("Matriz de dispersión (Pair Plot) de las 9 variables de comportamiento de clientes", y=1.01, fontsize=13.0, fontweight="bold")
    g.fig.savefig(FIG_DIR / "fig_01_pairplot.png", dpi=250, bbox_inches="tight")
    plt.close(g.fig)

    # Paso 3: Estadísticas descriptivas y disparidad de escalas/varianzas
    stats_escalas: Dict[str, Dict[str, float]] = {}
    for col in FEATURES:
        s = df_tratado[col]
        stats_escalas[col] = {
            "media": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "varianza": round(float(s.var()), 4),
            "min": round(float(s.min()), 3),
            "p50": round(float(s.median()), 3),
            "max": round(float(s.max()), 3),
            "rango": round(float(s.max() - s.min()), 3),
        }

    corr = df_tratado[FEATURES].corr().round(4)
    pares_fuertes = []
    for i, c1 in enumerate(FEATURES):
        for j in range(i + 1, len(FEATURES)):
            c2 = FEATURES[j]
            pares_fuertes.append((c1, c2, float(corr.loc[c1, c2])))
    pares_fuertes.sort(key=lambda x: abs(x[2]), reverse=True)

    eda_res = {
        "n_registros": int(len(df_tratado)),
        "total_valores_winsorizados": int(total_winsorizados),
        "outliers_por_variable": diagnostico_outliers,
        "estadisticas_escalas": stats_escalas,
        "top_pares_correlacionados": [
            {"var1": a, "var2": b, "r": round(r, 4)} for a, b, r in pares_fuertes[:6]
        ],
    }
    return df_tratado, eda_res


# ---------------------------------------------------------------------------
# 3. K-Means (codo, Silhouette, estandarizado vs bruto, centroides, PCA)
# 4. DBSCAN (4 combinaciones, PCA con anomalías, comparativa con K-Means)
# 5. Caracterización de segmentos
# ---------------------------------------------------------------------------
def ejecutar_clustering(df_tratado: pd.DataFrame) -> Dict[str, Any]:
    X_raw = df_tratado[FEATURES].to_numpy(dtype=float)

    # Estandarización obligatoria para clustering basado en distancias
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Pasos 4 y 5: Curva del codo (inercia) y Silhouette Score para k = 2..12
    ks = list(range(2, 13))
    inercias: List[float] = []
    silhouettes: List[float] = []

    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels_k = km.fit_predict(X_scaled)
        inercias.append(round(float(km.inertia_), 2))
        silhouettes.append(round(float(silhouette_score(X_scaled, labels_k)), 4))

    k_optimo = ks[int(np.argmax(silhouettes))]

    # Gráfico 2: Método del codo (Inercia)
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(ks, inercias, marker="o", lw=2.3, color="#1D4ED8", markersize=6.5)
    ax.axvline(k_optimo, color="#DC2626", linestyle="--", lw=1.6, label=f"k óptimo = {k_optimo}")
    idx_opt = ks.index(k_optimo)
    ax.scatter([k_optimo], [inercias[idx_opt]], color="#DC2626", s=85, zorder=5)
    ax.annotate(
        f"Codo en k={k_optimo}\n(Inercia={inercias[idx_opt]:,.0f})",
        xy=(k_optimo, inercias[idx_opt]),
        xytext=(k_optimo + 1.3, inercias[idx_opt] + 420),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
        fontsize=9.0, fontweight="bold", color="#991B1B",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Número de clusters (k)")
    ax.set_ylabel("Inercia intra-cluster (WCSS)")
    ax.set_title("Método del Codo — K-Means (k = 2 a 12)")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_02_metodo_codo.png", bbox_inches="tight")
    plt.close(fig)

    # Gráfico 3: Silhouette Score para k = 2..12
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(ks, silhouettes, marker="s", lw=2.3, color="#059669", markersize=6.5)
    ax.axvline(k_optimo, color="#DC2626", linestyle="--", lw=1.6, label=f"Máximo en k = {k_optimo}")
    ax.scatter([k_optimo], [silhouettes[idx_opt]], color="#DC2626", s=85, zorder=5)
    ax.annotate(
        f"Pico global: k={k_optimo}\n(Silhouette={silhouettes[idx_opt]:.4f})",
        xy=(k_optimo, silhouettes[idx_opt]),
        xytext=(k_optimo + 1.4, silhouettes[idx_opt] - 0.03),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
        fontsize=9.0, fontweight="bold", color="#991B1B",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Número de clusters (k)")
    ax.set_ylabel("Silhouette Score promedio")
    ax.set_title("Índice Silhouette — K-Means (k = 2 a 12)")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_03_silhouette_score.png", bbox_inches="tight")
    plt.close(fig)

    # Demostración obligatoria Pregunta 16: K-Means SIN estandarizar vs CON estandarizar
    km_scaled = KMeans(n_clusters=k_optimo, n_init=20, random_state=RANDOM_STATE)
    labels_scaled_raw = km_scaled.fit_predict(X_scaled)

    # Reordenar etiquetas 0..k-1 de manera estable para lectura de negocio
    # Orden por perfil: 0=Premium (mayor ticket), 1=Regular, 2=Cazador de Ofertas (mayor descuento), 3=Inactivo (mayor recencia)
    df_tmp = df_tratado.copy()
    df_tmp["_c"] = labels_scaled_raw
    medias_tmp = df_tmp.groupby("_c")[FEATURES].mean()
    c_premium = int(medias_tmp["ticket_promedio_usd"].idxmax())
    rest = [c for c in range(k_optimo) if c != c_premium]
    c_inactivo = int(medias_tmp.loc[rest, "dias_desde_ultima_compra"].idxmax())
    rest2 = [c for c in rest if c != c_inactivo]
    c_ofertas = int(medias_tmp.loc[rest2, "porcentaje_compras_con_descuento"].idxmax())
    c_regular = [c for c in rest2 if c != c_ofertas][0]
    mapa_orden = {c_premium: 0, c_regular: 1, c_ofertas: 2, c_inactivo: 3}
    labels_km = np.array([mapa_orden[c] for c in labels_scaled_raw])

    df_seg = df_tratado.copy()
    df_seg["cluster"] = labels_km

    km_unscaled = KMeans(n_clusters=k_optimo, n_init=20, random_state=RANDOM_STATE)
    labels_unscaled = km_unscaled.fit_predict(X_raw)

    sil_estandarizado = round(float(silhouette_score(X_scaled, labels_km)), 4)
    sil_sin_escalar_en_bruto = round(float(silhouette_score(X_raw, labels_unscaled)), 4)
    sil_sin_escalar_en_estandar = round(float(silhouette_score(X_scaled, labels_unscaled)), 4)
    ari_escalado_vs_bruto = round(float(adjusted_rand_score(labels_km, labels_unscaled)), 4)

    # Peso porcentual de cada variable en la varianza total sin escalar (distancia euclidiana^2)
    varianzas_raw = np.var(X_raw, axis=0)
    contrib_dist_bruta = {
        col: round(float(v / varianzas_raw.sum() * 100.0), 5)
        for col, v in zip(FEATURES, varianzas_raw)
    }

    # Paso 8: Heatmap de centroides en escala original (coloreado por z-score fila a fila)
    centroides_orig = df_seg.groupby("cluster")[FEATURES].mean()
    nombres_negocio = {
        0: "C0: Leal Premium",
        1: "C1: Regular Cotidiano",
        2: "C2: Cazador de Ofertas",
        3: "C3: Inactivo / En Riesgo",
    }
    centroides_plot = centroides_orig.T.copy()
    centroides_plot.index = [ETIQUETAS_HEATMAP[c] for c in centroides_plot.index]
    centroides_plot.columns = [nombres_negocio[c] for c in centroides_plot.columns]

    # Z-score por fila únicamente para la intensidad de color (anotaciones = escala original exacta)
    z_color = centroides_plot.sub(centroides_plot.mean(axis=1), axis=0).div(centroides_plot.std(axis=1), axis=0)
    anotaciones = pd.DataFrame(index=centroides_plot.index, columns=centroides_plot.columns, dtype=str)
    for orig_col, label_row in ETIQUETAS_HEATMAP.items():
        for c_id, col_name in nombres_negocio.items():
            val = centroides_orig.loc[c_id, orig_col]
            if orig_col == "ticket_promedio_usd":
                anotaciones.loc[label_row, col_name] = f"${val:.1f}"
            elif orig_col in ("porcentaje_compras_con_descuento", "tasa_abandono_carrito"):
                anotaciones.loc[label_row, col_name] = f"{val:.2f}"
            elif orig_col == "dias_desde_ultima_compra":
                anotaciones.loc[label_row, col_name] = f"{val:.1f} d"
            else:
                anotaciones.loc[label_row, col_name] = f"{val:.2f}"

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    sns.heatmap(
        z_color,
        annot=anotaciones,
        fmt="",
        cmap="YlGnBu",
        linewidths=0.7,
        cbar_kws={"label": "Posición relativa entre clusters (z-score por variable)"},
        annot_kws={"size": 9.8, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Heatmap de centroides de K-Means (k = 4) — Valores en escala original")
    ax.set_xlabel("Segmento descubierto (K-Means)")
    ax.set_ylabel("")
    plt.xticks(rotation=10, ha="center", fontsize=9.2)
    plt.yticks(rotation=0, fontsize=9.2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_04_heatmap_centroides.png", bbox_inches="tight")
    plt.close(fig)

    # Paso 9: PCA a 2 componentes y visualización de clusters de K-Means
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    var_pc1 = round(float(pca.explained_variance_ratio_[0] * 100.0), 2)
    var_pc2 = round(float(pca.explained_variance_ratio_[1] * 100.0), 2)
    var_total = round(var_pc1 + var_pc2, 2)

    # Centroides de K-Means proyectados al espacio PCA
    centroides_pca = np.vstack([X_pca[labels_km == c].mean(axis=0) for c in range(k_optimo)])

    colores_clusters = {0: "#1D4ED8", 1: "#059669", 2: "#D97706", 3: "#DC2626"}
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for c in range(k_optimo):
        mask = labels_km == c
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=32, alpha=0.72, color=colores_clusters[c],
            edgecolors="white", linewidths=0.35,
            label=f"{nombres_negocio[c]} (n={int(mask.sum())})",
        )
    ax.scatter(
        centroides_pca[:, 0], centroides_pca[:, 1],
        marker="*", s=260, color="#0F172A", edgecolors="white", linewidths=1.0,
        zorder=6, label="Centroides K-Means",
    )
    ax.set_xlabel(f"Componente Principal 1 — PC1 ({var_pc1:.2f}% varianza)")
    ax.set_ylabel(f"Componente Principal 2 — PC2 ({var_pc2:.2f}% varianza)")
    ax.set_title(f"Clusters K-Means (k = {k_optimo}) en espacio PCA 2D\n(Varianza explicada acumulada: {var_total:.2f}%)")
    ax.legend(loc="best", frameon=True, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05_pca_kmeans.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Paso 10: DBSCAN con 4 combinaciones de (eps, min_samples) guiadas por k-dist
    # -----------------------------------------------------------------------
    nn = NearestNeighbors(n_neighbors=8).fit(X_scaled)
    dists, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(dists[:, -1])
    kdist_quantiles = {
        "p85": round(float(np.quantile(k_dists, 0.85)), 3),
        "p90": round(float(np.quantile(k_dists, 0.90)), 3),
        "p95": round(float(np.quantile(k_dists, 0.95)), 3),
        "p98": round(float(np.quantile(k_dists, 0.98)), 3),
    }

    configs_dbscan = [
        (1.10, 10),
        (1.35, 8),
        (1.55, 10),
        (1.85, 8),
    ]
    resultados_dbscan: List[Dict[str, Any]] = []
    etiquetas_dbscan_por_cfg: Dict[tuple, np.ndarray] = {}

    for eps, ms in configs_dbscan:
        db = DBSCAN(eps=eps, min_samples=ms)
        lab = db.fit_predict(X_scaled)
        etiquetas_dbscan_por_cfg[(eps, ms)] = lab
        n_clusters_db = len(set(lab)) - (1 if -1 in lab else 0)
        n_ruido = int((lab == -1).sum())
        pct_ruido = round(n_ruido / len(lab) * 100.0, 2)
        mask_core = lab != -1
        sil_db = None
        if n_clusters_db >= 2 and mask_core.sum() > n_clusters_db:
            sil_db = round(float(silhouette_score(X_scaled[mask_core], lab[mask_core])), 4)
        ari_all = round(float(adjusted_rand_score(labels_km, lab)), 4)
        ari_core = round(float(adjusted_rand_score(labels_km[mask_core], lab[mask_core])), 4) if mask_core.sum() > 0 else 0.0
        resultados_dbscan.append({
            "eps": eps,
            "min_samples": ms,
            "n_clusters": int(n_clusters_db),
            "n_ruido": n_ruido,
            "pct_ruido": pct_ruido,
            "silhouette_sin_ruido": sil_db,
            "ari_vs_kmeans_total": ari_all,
            "ari_vs_kmeans_sin_ruido": ari_core,
        })

    # Seleccionar la mejor configuración: prioriza recuperar 4 clusters con ruido moderado (2%-6%) y mayor Silhouette
    candidatos_4 = [r for r in resultados_dbscan if r["n_clusters"] == k_optimo and 2.0 <= r["pct_ruido"] <= 6.0]
    if candidatos_4:
        mejor_db_cfg = max(candidatos_4, key=lambda r: (r["silhouette_sin_ruido"] or -1.0, r["ari_vs_kmeans_sin_ruido"]))
    else:
        mejor_db_cfg = max(
            resultados_dbscan,
            key=lambda r: (r["n_clusters"] >= 2, -(abs(r["n_clusters"] - k_optimo)), r["silhouette_sin_ruido"] or -1.0),
        )

    best_eps = mejor_db_cfg["eps"]
    best_ms = mejor_db_cfg["min_samples"]
    labels_db_best = etiquetas_dbscan_por_cfg[(best_eps, best_ms)]

    df_seg["cluster_dbscan"] = labels_db_best
    df_anomalias = df_seg[df_seg["cluster_dbscan"] == -1].copy()

    # Identificar 2 anomalías emblemáticas (1 perfil fraude/devoluciones y 1 perfil bot/scraper) para anotar en el gráfico
    anomalias_destacadas: List[Dict[str, Any]] = []
    if len(df_anomalias) > 0:
        # Fraude/devoluciones: alto ticket + altas devoluciones + alto descuento
        score_fraude = (
            df_anomalias["num_devoluciones_año"] / 10.0
            + df_anomalias["ticket_promedio_usd"] / 500.0
            + df_anomalias["porcentaje_compras_con_descuento"]
        )
        idx_fraude = score_fraude.idxmax()
        row_f = df_anomalias.loc[idx_fraude]

        # Bot/scraper: altas horas navegación + alto abandono + baja frecuencia + alta recencia
        rest_anom = df_anomalias.drop(index=[idx_fraude]) if len(df_anomalias) > 1 else df_anomalias
        score_bot = (
            rest_anom["horas_navegacion_semana"] / 30.0
            + rest_anom["tasa_abandono_carrito"]
            + rest_anom["dias_desde_ultima_compra"] / 365.0
            - rest_anom["frecuencia_compras_mes"] / 20.0
        )
        idx_bot = score_bot.idxmax()
        row_b = df_anomalias.loc[idx_bot]

        for etiqueta_tipo, r_idx, row in [
            ("Posible fraude devoluciones", idx_fraude, row_f),
            ("Posible bot / scraper", idx_bot, row_b),
        ]:
            anomalias_destacadas.append({
                "tipo": etiqueta_tipo,
                "idx": int(r_idx),
                "cliente_id": str(row["cliente_id"]),
                "cluster_kmeans_asignado": int(row["cluster"]),
                "frecuencia_compras_mes": float(row["frecuencia_compras_mes"]),
                "ticket_promedio_usd": float(row["ticket_promedio_usd"]),
                "dias_desde_ultima_compra": int(row["dias_desde_ultima_compra"]),
                "num_categorias_distintas": int(row["num_categorias_distintas"]),
                "porcentaje_compras_con_descuento": float(row["porcentaje_compras_con_descuento"]),
                "num_devoluciones_año": int(row["num_devoluciones_año"]),
                "horas_navegacion_semana": float(row["horas_navegacion_semana"]),
                "num_reviews_escritos": int(row["num_reviews_escritos"]),
                "tasa_abandono_carrito": float(row["tasa_abandono_carrito"]),
            })

    # Gráfico 6: DBSCAN clusters y anomalías en PCA 2D
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    paleta_db = ["#1D4ED8", "#059669", "#D97706", "#7C3AED", "#0891B2", "#BE185D"]
    unique_db = sorted([c for c in set(labels_db_best) if c != -1])
    for i, c in enumerate(unique_db):
        mask = labels_db_best == c
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=30, alpha=0.68, color=paleta_db[i % len(paleta_db)],
            edgecolors="white", linewidths=0.35,
            label=f"DBSCAN Cluster {c} (n={int(mask.sum())})",
        )
    mask_ruido = labels_db_best == -1
    ax.scatter(
        X_pca[mask_ruido, 0], X_pca[mask_ruido, 1],
        marker="X", s=68, color="#DC2626", edgecolors="#111827", linewidths=0.7,
        zorder=6, label=f"Ruido / Anomalías (-1) (n={int(mask_ruido.sum())})",
    )
    # Anotar los 2 clientes anómalos emblemáticos
    offsets = [(14, 14), (-82, -24)]
    for item, (dx, dy) in zip(anomalias_destacadas, offsets):
        px, py = X_pca[item["idx"], 0], X_pca[item["idx"], 1]
        ax.annotate(
            f"{item['cliente_id']}\n({item['tipo']})",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8, fontweight="bold", color="#991B1B",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#FEF2F2", "ec": "#DC2626", "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1},
            zorder=7,
        )
    ax.set_xlabel(f"Componente Principal 1 — PC1 ({var_pc1:.2f}% varianza)")
    ax.set_ylabel(f"Componente Principal 2 — PC2 ({var_pc2:.2f}% varianza)")
    ax.set_title(f"DBSCAN (eps={best_eps}, min_samples={best_ms}) en espacio PCA 2D\n({mejor_db_cfg['n_clusters']} clusters + {mejor_db_cfg['n_ruido']} anomalías)")
    ax.legend(loc="best", frameon=True, fontsize=8.0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_06_pca_dbscan.png", bbox_inches="tight")
    plt.close(fig)

    # Tabla de contingencia K-Means vs DBSCAN
    crosstab_km_db = pd.crosstab(df_seg["cluster"], df_seg["cluster_dbscan"]).to_dict()
    crosstab_serializable = {str(db_c): {str(km_c): int(cnt) for km_c, cnt in col_d.items()} for db_c, col_d in crosstab_km_db.items()}

    # Top 5 anomalías para reporte (ordenadas por distancia al centroide de su cluster K-Means)
    dist_a_centroide = np.linalg.norm(
        X_scaled - np.vstack([X_scaled[labels_km == c].mean(axis=0) for c in range(k_optimo)])[labels_km],
        axis=1,
    )
    df_seg["dist_centroide_std"] = np.round(dist_a_centroide, 3)
    top_anomalias = (
        df_seg[df_seg["cluster_dbscan"] == -1]
        .sort_values("dist_centroide_std", ascending=False)
        .head(6)[["cliente_id", "cluster", "dist_centroide_std"] + FEATURES]
        .to_dict(orient="records")
    )

    # Caracterización final por segmento K-Means
    caracterizacion: Dict[str, Dict[str, Any]] = {}
    for c in range(k_optimo):
        sub = df_seg[df_seg["cluster"] == c]
        caracterizacion[str(c)] = {
            "nombre": nombres_negocio[c],
            "n_clientes": int(len(sub)),
            "pct_clientes": round(float(len(sub) / len(df_seg) * 100.0), 2),
            "medias": {col: round(float(sub[col].mean()), 2) for col in FEATURES},
            "anomalias_dbscan_en_cluster": int((sub["cluster_dbscan"] == -1).sum()),
        }

    return {
        "kmeans_barrido": {
            "ks": ks,
            "inercias": inercias,
            "silhouettes": silhouettes,
            "k_optimo": int(k_optimo),
        },
        "comparacion_estandarizacion": {
            "silhouette_estandarizado": sil_estandarizado,
            "silhouette_sin_escalar_espacio_bruto": sil_sin_escalar_en_bruto,
            "silhouette_sin_escalar_espacio_estandarizado": sil_sin_escalar_en_estandar,
            "ari_estandarizado_vs_sin_escalar": ari_escalado_vs_bruto,
            "inercia_estandarizado": round(float(km_scaled.inertia_), 2),
            "inercia_sin_escalar": round(float(km_unscaled.inertia_), 2),
            "contribucion_varianza_bruta_pct": contrib_dist_bruta,
        },
        "pca_2d": {
            "var_pc1_pct": var_pc1,
            "var_pc2_pct": var_pc2,
            "var_total_pct": var_total,
            "var_perdida_pct": round(100.0 - var_total, 2),
        },
        "dbscan": {
            "kdist_quantiles_k8": kdist_quantiles,
            "combinaciones": resultados_dbscan,
            "mejor_config": mejor_db_cfg,
            "crosstab_kmeans_vs_dbscan": crosstab_serializable,
            "anomalias_destacadas": anomalias_destacadas,
            "top_anomalias": top_anomalias,
        },
        "segmentos_kmeans": caracterizacion,
    }


def main() -> None:
    print("1. Generando dataset original y coherente de 500 clientes de e-commerce...")
    df = generar_dataset_ecommerce(seed=RANDOM_STATE)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"   Guardado en: {CSV_PATH} ({len(df)} filas, {df.shape[1]} columnas)")

    print("2. Ejecutando EDA (detección/winsorización de outliers, pair plot y análisis de escalas)...")
    df_tratado, eda_res = ejecutar_eda(df)
    print(f"   Total de valores extremos winsorizados (P1–P99): {eda_res['total_valores_winsorizados']}")
    for col, d in eda_res["outliers_por_variable"].items():
        if d["iqr_15_count"] > 0 or d["zscore_gt3_count"] > 0:
            print(f"   - {col:32s}: IQR1.5={d['iqr_15_count']:2d} | IQR3.0={d['iqr_30_count']:2d} | |Z|>3={d['zscore_gt3_count']:2d} | winsor={d['winsorizados']:2d}")

    print("3. Ejecutando K-Means (k=2..12), comparación sin escalar, PCA y DBSCAN...")
    cl_res = ejecutar_clustering(df_tratado)
    kb = cl_res["kmeans_barrido"]
    print(f"   k óptimo seleccionado: k={kb['k_optimo']}")
    print("   Barrido k=2..12 (k: inercia | silhouette):")
    for k, iner, sil in zip(kb["ks"], kb["inercias"], kb["silhouettes"]):
        print(f"     k={k:2d} -> Inercia={iner:8.2f} | Silhouette={sil:.4f}")

    comp = cl_res["comparacion_estandarizacion"]
    print("   Comparación estandarización (k=4):")
    print(f"     Silhouette estandarizado                  : {comp['silhouette_estandarizado']:.4f}")
    print(f"     Silhouette sin escalar (espacio estándar) : {comp['silhouette_sin_escalar_espacio_estandarizado']:.4f}")
    print(f"     Silhouette sin escalar (espacio bruto)    : {comp['silhouette_sin_escalar_espacio_bruto']:.4f}")
    print(f"     ARI (estandarizado vs sin escalar)        : {comp['ari_estandarizado_vs_sin_escalar']:.4f}")
    print(f"   PCA 2D varianza explicada: PC1={cl_res['pca_2d']['var_pc1_pct']}% + PC2={cl_res['pca_2d']['var_pc2_pct']}% = {cl_res['pca_2d']['var_total_pct']}%")

    print("   DBSCAN combinaciones evaluadas:")
    for r in cl_res["dbscan"]["combinaciones"]:
        print(f"     eps={r['eps']:.2f}, ms={r['min_samples']:2d} -> clusters={r['n_clusters']} | ruido={r['n_ruido']:3d} ({r['pct_ruido']:5.2f}%) | sil={r['silhouette_sin_ruido']} | ARI_core={r['ari_vs_kmeans_sin_ruido']}")
    print(f"   Mejor DBSCAN: {cl_res['dbscan']['mejor_config']}")
    print("   Anomalías destacadas:", [(a["cliente_id"], a["tipo"], a["cluster_kmeans_asignado"]) for a in cl_res["dbscan"]["anomalias_destacadas"]])

    print("   Segmentos K-Means:")
    for c_id, info in cl_res["segmentos_kmeans"].items():
        m = info["medias"]
        print(f"     {info['nombre']:25s} (n={info['n_clientes']:3d}, {info['pct_clientes']:5.1f}%) | "
              f"frec={m['frecuencia_compras_mes']:5.2f} | ticket=${m['ticket_promedio_usd']:6.1f} | "
              f"rec={m['dias_desde_ultima_compra']:5.1f}d | desc={m['porcentaje_compras_con_descuento']:.2f} | "
              f"aband={m['tasa_abandono_carrito']:.2f} | anom_db={info['anomalias_dbscan_en_cluster']}")

    salida = {"eda": eda_res, "clustering": cl_res}
    JSON_PATH.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"4. Resultados exportados a: {JSON_PATH}")


if __name__ == "__main__":
    main()
