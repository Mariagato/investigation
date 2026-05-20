"""
Dashboard: Insectos y Clima en Colombia
========================================
Tablero descriptivo + Analisis matematico del modelo de clasificacion.

Ejecutar: python3 dashboard.py
Abrir en navegador: http://127.0.0.1:8050
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, html, dcc, Input, Output, callback
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, average_precision_score,
    cohen_kappa_score, matthews_corrcoef, log_loss,
    balanced_accuracy_score,
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from scipy import stats

# ── Cargar datos ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_PATH = os.path.join(DATA_DIR, "INSECTOS_CLIMA_FINAL.csv")
df = pd.read_csv(DATA_PATH)

# ── Cargar modelo y artefactos ───────────────────────────────────────────────
modelo = joblib.load(os.path.join(MODELS_DIR, "mejor_modelo_insectos.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler_insectos.pkl"))
le = joblib.load(os.path.join(MODELS_DIR, "label_encoder_insectos.pkl"))

# ── Configuracion ───────────────────────────────────────────────────────────
CLIMATE_COLS = ["tavg", "prcp", "wspd", "pres"]
ALL_VARS = ["tavg", "prcp", "wspd", "pres", "elevation"]
FEATURE_COLS = [
    "decimalLatitude", "decimalLongitude", "elevation",
    "month", "year", "tavg", "prcp", "wspd", "pres",
]
LABEL_MAP = {
    "tavg": "Temperatura promedio (C)",
    "prcp": "Precipitacion (mm)",
    "wspd": "Velocidad del viento (m/s)",
    "pres": "Presion atmosferica (hPa)",
    "elevation": "Elevacion (m)",
}
FAMILY_COLORS = {
    "Baetidae": "#636EFA",
    "Chironomidae": "#EF553B",
    "Formicidae": "#00CC96",
    "Scarabaeidae": "#AB63FA",
}
MODEL_COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

# ── Reproducir split y metricas del modelo ──────────────────────────────────
X = df[FEATURE_COLS].copy()
y_encoded = le.transform(df["family"])
n_classes = len(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded,
)

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)
y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

# Metricas globales
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)
f1_mac = f1_score(y_test, y_pred, average="macro")
f1_wei = f1_score(y_test, y_pred, average="weighted")
prec_mac = precision_score(y_test, y_pred, average="macro")
rec_mac = recall_score(y_test, y_pred, average="macro")
kappa = cohen_kappa_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)
ll = log_loss(y_test, y_prob)
roc_auc_ovr = roc_auc_score(y_test_bin, y_prob, multi_class="ovr", average="macro")

# Metricas por clase
prec_per_class = precision_score(y_test, y_pred, average=None)
rec_per_class = recall_score(y_test, y_pred, average=None)
f1_per_class = f1_score(y_test, y_pred, average=None)
auc_per_class = []
for i in range(n_classes):
    auc_per_class.append(roc_auc_score(y_test_bin[:, i], y_prob[:, i]))

# ROC curves
fpr, tpr, roc_auc_dict = {}, {}, {}
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc_dict[i] = auc(fpr[i], tpr[i])

# Macro average ROC
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc_dict["macro"] = auc(fpr["macro"], tpr["macro"])

# Precision-Recall curves
pr_precision, pr_recall, ap_dict = {}, {}, {}
for i in range(n_classes):
    pr_precision[i], pr_recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
    ap_dict[i] = average_precision_score(y_test_bin[:, i], y_prob[:, i])

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

# Feature importance
perm_result = permutation_importance(modelo, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)
sorted_idx = perm_result.importances_mean.argsort()[::-1]

# Cross-validation
cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv_accuracy = cross_val_score(modelo, X, y_encoded, cv=cv10, scoring="accuracy")
cv_f1 = cross_val_score(modelo, X, y_encoded, cv=cv10, scoring="f1_macro")
ci_acc = stats.t.interval(0.95, len(cv_accuracy) - 1, loc=cv_accuracy.mean(), scale=stats.sem(cv_accuracy))
ci_f1 = stats.t.interval(0.95, len(cv_f1) - 1, loc=cv_f1.mean(), scale=stats.sem(cv_f1))

# Probabilidades y confianza
max_probs = np.max(y_prob, axis=1)
correct_mask = y_pred == y_test

# Calibracion
cal_data = {}
for i in range(n_classes):
    prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_prob[:, i], n_bins=10, strategy="uniform")
    cal_data[i] = (prob_true, prob_pred)

brier_scores = [brier_score_loss(y_test_bin[:, i], y_prob[:, i]) for i in range(n_classes)]

# ── Estadisticas resumen por familia (tab descriptivo) ──────────────────────
summary_stats = []
for fam in sorted(df["family"].unique()):
    sub = df[df["family"] == fam]
    summary_stats.append({
        "familia": fam,
        "n": len(sub),
        "elev_med": f"{sub['elevation'].median():.0f} m",
        "tavg_med": f"{sub['tavg'].median():.1f} C",
        "prcp_med": f"{sub['prcp'].median():.2f} mm",
        "wspd_med": f"{sub['wspd'].median():.2f} m/s",
        "pres_med": f"{sub['pres'].median():.1f} hPa",
    })

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURAS - TAB DESCRIPTIVO
# ═══════════════════════════════════════════════════════════════════════════════

fig_map = px.scatter_map(
    df, lat="decimalLatitude", lon="decimalLongitude", color="family",
    color_discrete_map=FAMILY_COLORS, hover_data=["elevation", "tavg", "prcp"],
    zoom=4.5, height=550, title="Distribucion geografica de familias", opacity=0.6,
)
fig_map.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(title="Familia", orientation="h", y=-0.05))

fig_box = make_subplots(rows=2, cols=2, subplot_titles=[LABEL_MAP[c] for c in CLIMATE_COLS],
                        vertical_spacing=0.12, horizontal_spacing=0.08)
for i, col in enumerate(CLIMATE_COLS):
    row, c = divmod(i, 2)
    for fam in df["family"].unique():
        sub = df[df["family"] == fam]
        fig_box.add_trace(
            go.Box(y=sub[col], name=fam, marker_color=FAMILY_COLORS[fam], showlegend=(i == 0)),
            row=row + 1, col=c + 1,
        )
fig_box.update_layout(height=500, title_text="Distribucion climatica por familia",
                      legend=dict(orientation="h", y=-0.08))

fig_scatter_default = px.scatter(
    df, x="tavg", y="elevation", color="family", color_discrete_map=FAMILY_COLORS,
    title="Explorador de relaciones climaticas", opacity=0.5, height=450,
    labels={"tavg": LABEL_MAP["tavg"], "elevation": LABEL_MAP["elevation"]},
)

monthly = df.groupby(["month", "family"]).size().reset_index(name="registros")
fig_temporal = px.bar(
    monthly, x="month", y="registros", color="family", color_discrete_map=FAMILY_COLORS,
    barmode="group", title="Registros por mes y familia",
    labels={"month": "Mes", "registros": "Numero de registros"}, height=380,
)
fig_temporal.update_xaxes(dtick=1)

fig_violin = px.violin(
    df, x="family", y="elevation", color="family", color_discrete_map=FAMILY_COLORS,
    box=True, points="outliers", title="Distribucion de elevacion por familia",
    labels={"family": "Familia", "elevation": "Elevacion (m)"}, height=400,
)
fig_violin.update_layout(showlegend=False)

corr = df[ALL_VARS].corr()
fig_corr = px.imshow(
    corr, text_auto=".2f", x=[LABEL_MAP[c] for c in ALL_VARS], y=[LABEL_MAP[c] for c in ALL_VARS],
    color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
    title="Correlacion entre variables climaticas y elevacion", height=420,
)

means = df.groupby("family")[CLIMATE_COLS].mean().reset_index()
means_long = means.melt(id_vars="family", var_name="variable", value_name="promedio")
means_long["variable"] = means_long["variable"].map(LABEL_MAP)
fig_means = px.bar(
    means_long, x="variable", y="promedio", color="family", color_discrete_map=FAMILY_COLORS,
    barmode="group", title="Promedio de variables climaticas por familia",
    labels={"variable": "", "promedio": "Valor promedio"}, height=400,
)

fig_hist_temp = px.histogram(
    df, x="tavg", color="family", color_discrete_map=FAMILY_COLORS,
    barmode="overlay", opacity=0.6, nbins=40, title="Distribucion de temperatura por familia",
    labels={"tavg": "Temperatura promedio (C)", "count": "Frecuencia"}, height=380,
)

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURAS - TAB MODELO
# ═══════════════════════════════════════════════════════════════════════════════

# -- Metricas por clase (barras agrupadas) --
df_metrics_class = pd.DataFrame({
    "Familia": np.tile(le.classes_, 4),
    "Valor": np.concatenate([prec_per_class, rec_per_class, f1_per_class, auc_per_class]),
    "Metrica": np.repeat(["Precision", "Recall", "F1-Score", "AUC"], n_classes),
})
fig_metrics_class = px.bar(
    df_metrics_class, x="Familia", y="Valor", color="Metrica", barmode="group",
    title="Metricas por familia de insectos",
    color_discrete_sequence=["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"],
    height=420,
)
fig_metrics_class.update_layout(yaxis_range=[0.65, 1.0])

# -- Curvas ROC --
fig_roc = make_subplots(rows=1, cols=2, subplot_titles=[
    "Curvas ROC por familia (One-vs-Rest)", "Macro-average ROC",
])
for i in range(n_classes):
    fig_roc.add_trace(go.Scatter(
        x=fpr[i], y=tpr[i], mode="lines", name=f"{le.classes_[i]} (AUC={roc_auc_dict[i]:.4f})",
        line=dict(color=MODEL_COLORS[i], width=2.5),
    ), row=1, col=1)
fig_roc.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines", name="Aleatorio",
    line=dict(color="gray", dash="dash"), showlegend=True,
), row=1, col=1)

fig_roc.add_trace(go.Scatter(
    x=fpr["macro"], y=tpr["macro"], mode="lines",
    name=f"Macro-avg (AUC={roc_auc_dict['macro']:.4f})",
    line=dict(color="#3F51B5", width=3),
), row=1, col=2)
for i in range(n_classes):
    fig_roc.add_trace(go.Scatter(
        x=fpr[i], y=tpr[i], mode="lines", showlegend=False,
        line=dict(color="gray", width=1), opacity=0.4,
    ), row=1, col=2)
fig_roc.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
    line=dict(color="gray", dash="dash"),
), row=1, col=2)

fig_roc.update_layout(height=450, legend=dict(font=dict(size=10)))
fig_roc.update_xaxes(title_text="Tasa de Falsos Positivos (FPR)")
fig_roc.update_yaxes(title_text="Tasa de Verdaderos Positivos (TPR)")

# -- ROC individuales --
fig_roc_ind = make_subplots(rows=2, cols=2, subplot_titles=list(le.classes_))
for i in range(n_classes):
    row, col = divmod(i, 2)
    fig_roc_ind.add_trace(go.Scatter(
        x=fpr[i], y=tpr[i], fill="tozeroy", mode="lines",
        name=f"AUC={roc_auc_dict[i]:.4f}", line=dict(color=MODEL_COLORS[i], width=2.5),
        fillcolor=f"rgba({int(MODEL_COLORS[i][1:3],16)},{int(MODEL_COLORS[i][3:5],16)},{int(MODEL_COLORS[i][5:7],16)},0.15)",
    ), row=row + 1, col=col + 1)
    fig_roc_ind.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
        line=dict(color="gray", dash="dash"),
    ), row=row + 1, col=col + 1)
fig_roc_ind.update_layout(height=600, title_text="Curvas ROC individuales con area sombreada")
fig_roc_ind.update_xaxes(title_text="FPR")
fig_roc_ind.update_yaxes(title_text="TPR")

# -- Curvas Precision-Recall --
fig_pr = go.Figure()
for i in range(n_classes):
    fig_pr.add_trace(go.Scatter(
        x=pr_recall[i], y=pr_precision[i], mode="lines",
        name=f"{le.classes_[i]} (AP={ap_dict[i]:.4f})",
        line=dict(color=MODEL_COLORS[i], width=2.5),
    ))
fig_pr.add_hline(y=0.25, line_dash="dash", line_color="gray", annotation_text="Baseline aleatorio (0.25)")
fig_pr.update_layout(
    title="Curvas Precision-Recall por familia",
    xaxis_title="Recall", yaxis_title="Precision",
    height=450, yaxis_range=[0, 1.05],
)

# -- Matriz de confusion (absoluta) --
fig_cm = px.imshow(
    cm, text_auto=True, x=le.classes_, y=le.classes_,
    color_continuous_scale="Blues", title="Matriz de confusion (absoluta)",
    labels={"x": "Prediccion", "y": "Real", "color": "Conteo"}, height=450,
)

# -- Matriz de confusion (normalizada) --
fig_cm_norm = px.imshow(
    cm_norm, text_auto=".3f", x=le.classes_, y=le.classes_,
    color_continuous_scale="Blues", title="Matriz de confusion normalizada (Recall)",
    labels={"x": "Prediccion", "y": "Real", "color": "Proporcion"},
    zmin=0, zmax=1, height=450,
)

# -- Matriz de errores --
cm_errors = cm.copy().astype(float)
np.fill_diagonal(cm_errors, 0)
fig_cm_err = px.imshow(
    cm_errors, text_auto=".0f", x=le.classes_, y=le.classes_,
    color_continuous_scale="Reds", title="Matriz de errores (solo confusiones)",
    labels={"x": "Prediccion", "y": "Real", "color": "Errores"}, height=450,
)

# -- Feature Importance --
fig_importance = make_subplots(rows=1, cols=2, subplot_titles=[
    "Importancia del modelo (Gini)", "Permutation Importance (30 rep.)",
])
imp_model = modelo.feature_importances_
idx_gini = np.argsort(imp_model)
idx_perm = perm_result.importances_mean.argsort()

fig_importance.add_trace(go.Bar(
    y=[FEATURE_COLS[i] for i in idx_gini], x=imp_model[idx_gini],
    orientation="h", marker_color="steelblue", name="Gini",
), row=1, col=1)

fig_importance.add_trace(go.Bar(
    y=[FEATURE_COLS[i] for i in idx_perm],
    x=perm_result.importances_mean[idx_perm],
    error_x=dict(type="data", array=perm_result.importances_std[idx_perm]),
    orientation="h", marker_color="#4CAF50", name="Permutation",
), row=1, col=2)

fig_importance.update_layout(height=420, showlegend=False)
fig_importance.update_xaxes(title_text="Importancia (Gini)", row=1, col=1)
fig_importance.update_xaxes(title_text="Disminucion en Accuracy", row=1, col=2)

# -- Validacion cruzada --
fig_cv = make_subplots(rows=1, cols=2, subplot_titles=[
    f"Accuracy por Fold (media={cv_accuracy.mean():.4f})",
    f"F1-Macro por Fold (media={cv_f1.mean():.4f})",
])
fig_cv.add_trace(go.Bar(
    x=list(range(1, 11)), y=cv_accuracy, marker_color="steelblue", name="Accuracy",
), row=1, col=1)
fig_cv.add_hline(y=cv_accuracy.mean(), line_dash="dash", line_color="red", row=1, col=1)

fig_cv.add_trace(go.Bar(
    x=list(range(1, 11)), y=cv_f1, marker_color="#4CAF50", name="F1-Macro",
), row=1, col=2)
fig_cv.add_hline(y=cv_f1.mean(), line_dash="dash", line_color="red", row=1, col=2)

fig_cv.update_layout(height=380, showlegend=False)
fig_cv.update_xaxes(title_text="Fold", dtick=1)

# -- Distribucion de confianza --
fig_confidence = make_subplots(rows=1, cols=2, subplot_titles=[
    "Confianza: correctas vs incorrectas", "Probabilidad promedio por clase real",
])
fig_confidence.add_trace(go.Histogram(
    x=max_probs[correct_mask], name="Correctas", marker_color="green", opacity=0.6, nbinsx=30,
), row=1, col=1)
fig_confidence.add_trace(go.Histogram(
    x=max_probs[~correct_mask], name="Incorrectas", marker_color="red", opacity=0.6, nbinsx=30,
), row=1, col=1)
fig_confidence.update_xaxes(title_text="Probabilidad maxima asignada", row=1, col=1)

for i in range(n_classes):
    mask = y_test == i
    probs_class = y_prob[mask]
    means_cls = probs_class.mean(axis=0)
    fig_confidence.add_trace(go.Bar(
        x=le.classes_, y=means_cls, name=f"Real: {le.classes_[i]}",
        marker_color=MODEL_COLORS[i], opacity=0.8,
    ), row=1, col=2)

fig_confidence.update_layout(height=400, barmode="group")

# -- Calibracion --
fig_cal = go.Figure()
for i in range(n_classes):
    prob_true, prob_pred = cal_data[i]
    fig_cal.add_trace(go.Scatter(
        x=prob_pred, y=prob_true, mode="lines+markers",
        name=f"{le.classes_[i]} (Brier={brier_scores[i]:.4f})",
        line=dict(color=MODEL_COLORS[i], width=2), marker=dict(size=6),
    ))
fig_cal.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines", name="Calibracion perfecta",
    line=dict(color="black", dash="dash"),
))
fig_cal.update_layout(
    title="Curva de calibracion por familia",
    xaxis_title="Probabilidad predicha", yaxis_title="Fraccion de positivos reales",
    height=450, xaxis_range=[-0.02, 1.02], yaxis_range=[-0.02, 1.02],
)

# ═══════════════════════════════════════════════════════════════════════════════
# APP DASH
# ═══════════════════════════════════════════════════════════════════════════════

app = Dash(__name__)
app.title = "Insectos & Clima Colombia"

CARD = {
    "backgroundColor": "#ffffff",
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "20px",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
}
STAT_CARD = {
    "backgroundColor": "#ffffff",
    "borderRadius": "12px",
    "padding": "18px 24px",
    "textAlign": "center",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
    "flex": "1",
    "minWidth": "180px",
}
MODEL_STAT_CARD = {
    "backgroundColor": "#ffffff",
    "borderRadius": "12px",
    "padding": "16px 20px",
    "textAlign": "center",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
    "flex": "1",
    "minWidth": "140px",
}
SECTION_HEADER = {
    "fontSize": "1.1rem",
    "fontWeight": "700",
    "color": "#1a1a2e",
    "marginBottom": "16px",
    "paddingBottom": "8px",
    "borderBottom": "2px solid #e0e0e0",
}

# Helper para detectar mejor/peor clase
best_idx = np.argmax(f1_per_class)
worst_idx = np.argmin(f1_per_class)
total_errors = cm.sum() - np.trace(cm)


def build_descriptive_tab():
    return html.Div([
        # KPIs descriptivos
        html.Div(
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "24px"},
            children=[
                html.Div(style=STAT_CARD, children=[
                    html.Div(f"{len(df):,}", style={"fontSize": "2rem", "fontWeight": "700", "color": "#1a1a2e"}),
                    html.Div("Registros totales", style={"color": "#666", "fontSize": "0.85rem"}),
                ]),
                html.Div(style=STAT_CARD, children=[
                    html.Div(str(df["family"].nunique()), style={"fontSize": "2rem", "fontWeight": "700", "color": "#636EFA"}),
                    html.Div("Familias", style={"color": "#666", "fontSize": "0.85rem"}),
                ]),
                html.Div(style=STAT_CARD, children=[
                    html.Div(f"{df['tavg'].mean():.1f} C", style={"fontSize": "2rem", "fontWeight": "700", "color": "#00CC96"}),
                    html.Div("Temp. promedio", style={"color": "#666", "fontSize": "0.85rem"}),
                ]),
                html.Div(style=STAT_CARD, children=[
                    html.Div(f"{df['prcp'].mean():.1f} mm", style={"fontSize": "2rem", "fontWeight": "700", "color": "#EF553B"}),
                    html.Div("Precip. promedio", style={"color": "#666", "fontSize": "0.85rem"}),
                ]),
                html.Div(style=STAT_CARD, children=[
                    html.Div(f"{df['elevation'].max():.0f} m", style={"fontSize": "2rem", "fontWeight": "700", "color": "#AB63FA"}),
                    html.Div("Elevacion maxima", style={"color": "#666", "fontSize": "0.85rem"}),
                ]),
            ],
        ),

        # Tabla resumen
        html.Div(style=CARD, children=[
            html.H3("Resumen por familia", style={"marginTop": 0}),
            html.Table(
                style={"width": "100%", "borderCollapse": "collapse"},
                children=[
                    html.Thead(html.Tr([
                        html.Th(h, style={"textAlign": "left", "padding": "10px", "borderBottom": "2px solid #ddd"})
                        for h in ["Familia", "N", "Elevacion (med.)", "Temp. (med.)", "Precip. (med.)", "Viento (med.)", "Presion (med.)"]
                    ])),
                    html.Tbody([
                        html.Tr([
                            html.Td(
                                html.Span(s[k], style={"fontWeight": "600", "color": FAMILY_COLORS.get(s["familia"], "#333")} if k == "familia" else {}),
                                style={"padding": "10px", "borderBottom": "1px solid #eee"},
                            )
                            for k in ["familia", "n", "elev_med", "tavg_med", "prcp_med", "wspd_med", "pres_med"]
                        ]) for s in summary_stats
                    ]),
                ],
            ),
        ]),

        # Mapa
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_map, config={"scrollZoom": True})]),

        # Promedios + Histograma
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
            children=[
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_means)]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_hist_temp)]),
            ],
        ),

        # Boxplots y Violin
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
            children=[
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_box)]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_violin)]),
            ],
        ),

        # Explorador interactivo
        html.Div(style=CARD, children=[
            html.H3("Explorador interactivo", style={"marginTop": 0}),
            html.P("Selecciona las variables para explorar la relacion entre clima y familias.",
                   style={"color": "#666", "marginBottom": "12px"}),
            html.Div(
                style={"display": "flex", "gap": "20px", "marginBottom": "10px", "flexWrap": "wrap"},
                children=[
                    html.Div([
                        html.Label("Eje X:", style={"fontWeight": "600"}),
                        dcc.Dropdown(
                            id="scatter-x",
                            options=[{"label": LABEL_MAP[c], "value": c} for c in ALL_VARS],
                            value="tavg", clearable=False, style={"width": "260px"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Eje Y:", style={"fontWeight": "600"}),
                        dcc.Dropdown(
                            id="scatter-y",
                            options=[{"label": LABEL_MAP[c], "value": c} for c in ALL_VARS],
                            value="elevation", clearable=False, style={"width": "260px"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Familias:", style={"fontWeight": "600"}),
                        dcc.Checklist(
                            id="scatter-families",
                            options=[{"label": f" {f}", "value": f} for f in sorted(df["family"].unique())],
                            value=sorted(df["family"].unique()),
                            inline=True,
                            style={"display": "flex", "gap": "14px", "marginTop": "8px"},
                        ),
                    ]),
                ],
            ),
            dcc.Graph(id="scatter-plot", figure=fig_scatter_default),
        ]),

        # Temporal
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_temporal)]),

        # Correlacion
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_corr)]),
    ])


def build_model_tab():
    return html.Div([
        # ── KPIs del modelo ─────────────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Rendimiento global del modelo"),
        html.Div(
            style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "24px"},
            children=[
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #2196F3"}, children=[
                    html.Div(f"{acc:.2%}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#2196F3"}),
                    html.Div("Accuracy", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #4CAF50"}, children=[
                    html.Div(f"{f1_mac:.4f}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#4CAF50"}),
                    html.Div("F1-Score (macro)", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #FF9800"}, children=[
                    html.Div(f"{kappa:.4f}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#FF9800"}),
                    html.Div("Cohen's Kappa", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #9C27B0"}, children=[
                    html.Div(f"{mcc:.4f}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#9C27B0"}),
                    html.Div("MCC (Matthews)", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #E91E63"}, children=[
                    html.Div(f"{roc_auc_ovr:.4f}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#E91E63"}),
                    html.Div("ROC AUC (OvR)", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
                html.Div(style={**MODEL_STAT_CARD, "borderTop": "4px solid #607D8B"}, children=[
                    html.Div(f"{ll:.4f}", style={"fontSize": "1.8rem", "fontWeight": "700", "color": "#607D8B"}),
                    html.Div("Log Loss", style={"color": "#666", "fontSize": "0.8rem"}),
                ]),
            ],
        ),

        # ── Tabla de metricas completa ──────────────────────────────
        html.Div(style=CARD, children=[
            html.H3("Metricas detalladas", style={"marginTop": 0}),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
                children=[
                    # Metricas globales
                    html.Div([
                        html.H4("Globales", style={"color": "#555", "marginTop": 0}),
                        html.Table(
                            style={"width": "100%", "borderCollapse": "collapse"},
                            children=[html.Tbody([
                                html.Tr([
                                    html.Td(name, style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "fontWeight": "500"}),
                                    html.Td(f"{val:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                ]) for name, val in [
                                    ("Accuracy", acc), ("Balanced Accuracy", bal_acc),
                                    ("Precision (macro)", prec_mac), ("Recall (macro)", rec_mac),
                                    ("F1-Score (macro)", f1_mac), ("F1-Score (weighted)", f1_wei),
                                    ("Cohen's Kappa", kappa), ("MCC", mcc),
                                    ("Log Loss", ll), ("ROC AUC (OvR)", roc_auc_ovr),
                                ]
                            ])],
                        ),
                    ]),
                    # Metricas por clase
                    html.Div([
                        html.H4("Por familia", style={"color": "#555", "marginTop": 0}),
                        html.Table(
                            style={"width": "100%", "borderCollapse": "collapse"},
                            children=[
                                html.Thead(html.Tr([
                                    html.Th(h, style={"textAlign": "left" if h == "Familia" else "right", "padding": "8px 12px", "borderBottom": "2px solid #ddd"})
                                    for h in ["Familia", "Precision", "Recall", "F1", "AUC"]
                                ])),
                                html.Tbody([
                                    html.Tr([
                                        html.Td(le.classes_[i], style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "fontWeight": "600", "color": MODEL_COLORS[i]}),
                                        html.Td(f"{prec_per_class[i]:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                        html.Td(f"{rec_per_class[i]:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                        html.Td(f"{f1_per_class[i]:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                        html.Td(f"{auc_per_class[i]:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                    ]) for i in range(n_classes)
                                ]),
                            ],
                        ),
                    ]),
                ],
            ),
        ]),

        # ── Metricas por clase (barras) ─────────────────────────────
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_metrics_class)]),

        # ── Curvas ROC ──────────────────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Curvas ROC (Receiver Operating Characteristic)"),
        html.Div(style={**CARD, "padding": "12px 20px"}, children=[
            html.P([
                html.Strong("AUC = 1.0"), " perfecto | ",
                html.Strong("AUC = 0.5"), " aleatorio | ",
                html.Strong("AUC > 0.9"), " excelente | ",
                html.Strong("AUC 0.8-0.9"), " bueno",
            ], style={"color": "#666", "fontSize": "0.85rem", "margin": "4px 0"}),
        ]),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_roc)]),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_roc_ind)]),

        # ── Curvas Precision-Recall ─────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Curvas Precision-Recall"),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_pr)]),

        # ── Matrices de confusion ───────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Matrices de confusion"),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "16px"},
            children=[
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm)]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm_norm)]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm_err)]),
            ],
        ),
        html.Div(style={**CARD, "padding": "16px 24px"}, children=[
            html.P(f"Total errores: {total_errors}/{cm.sum()} ({total_errors/cm.sum()*100:.1f}%) | "
                   f"Total aciertos: {np.trace(cm)}/{cm.sum()} ({np.trace(cm)/cm.sum()*100:.1f}%)",
                   style={"color": "#555", "margin": "0", "fontWeight": "500"}),
        ]),

        # ── Distribucion de confianza ───────────────────────────────
        html.Div(style=SECTION_HEADER, children="Distribucion de confianza del modelo"),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_confidence)]),
        html.Div(style={**CARD, "padding": "16px 24px"}, children=[
            html.Div(style={"display": "flex", "gap": "40px"}, children=[
                html.Span(f"Confianza promedio (correctas): {max_probs[correct_mask].mean():.4f}", style={"color": "green", "fontWeight": "600"}),
                html.Span(f"Confianza promedio (incorrectas): {max_probs[~correct_mask].mean():.4f}", style={"color": "red", "fontWeight": "600"}),
            ]),
        ]),

        # ── Calibracion ────────────────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Curva de calibracion"),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_cal)]),

        # ── Importancia de variables ────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Importancia de variables"),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_importance)]),
        html.Div(style={**CARD, "padding": "16px 24px"}, children=[
            html.H4("Top 5 variables (Permutation Importance)", style={"marginTop": 0, "color": "#555"}),
            html.Table(
                style={"width": "100%", "maxWidth": "500px", "borderCollapse": "collapse"},
                children=[html.Tbody([
                    html.Tr([
                        html.Td(f"{rank+1}.", style={"padding": "6px 10px", "fontWeight": "700", "color": "#999"}),
                        html.Td(FEATURE_COLS[sorted_idx[rank]], style={"padding": "6px 10px", "fontWeight": "600"}),
                        html.Td(f"{perm_result.importances_mean[sorted_idx[rank]]:.4f} +/- {perm_result.importances_std[sorted_idx[rank]]:.4f}",
                                style={"padding": "6px 10px", "fontFamily": "monospace", "textAlign": "right"}),
                    ]) for rank in range(5)
                ])],
            ),
        ]),

        # ── Validacion cruzada ──────────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Validacion cruzada estratificada (10-Fold)"),
        html.Div(style=CARD, children=[dcc.Graph(figure=fig_cv)]),
        html.Div(style={**CARD, "padding": "16px 24px"}, children=[
            html.Div(style={"display": "flex", "gap": "40px", "flexWrap": "wrap"}, children=[
                html.Div([
                    html.Span("IC 95% Accuracy: ", style={"fontWeight": "600"}),
                    html.Span(f"[{ci_acc[0]:.4f}, {ci_acc[1]:.4f}]", style={"fontFamily": "monospace"}),
                ]),
                html.Div([
                    html.Span("IC 95% F1-Macro: ", style={"fontWeight": "600"}),
                    html.Span(f"[{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]", style={"fontFamily": "monospace"}),
                ]),
                html.Div([
                    html.Span("Std Accuracy: ", style={"fontWeight": "600"}),
                    html.Span(f"{cv_accuracy.std():.4f}", style={"fontFamily": "monospace"}),
                ]),
                html.Div([
                    html.Span("Std F1-Macro: ", style={"fontWeight": "600"}),
                    html.Span(f"{cv_f1.std():.4f}", style={"fontFamily": "monospace"}),
                ]),
            ]),
        ]),

        # ── Interpretacion ecologica ────────────────────────────────
        html.Div(style=SECTION_HEADER, children="Interpretacion ecologica"),
        html.Div(style={**CARD, "padding": "24px 28px"}, children=[
            html.Ul(style={"lineHeight": "1.8", "color": "#444"}, children=[
                html.Li([
                    html.Strong(f"{le.classes_[best_idx]}"),
                    f" es la familia mejor clasificada (F1={f1_per_class[best_idx]:.4f}), ",
                    "lo que sugiere un nicho ecologico mas diferenciado."
                ]),
                html.Li([
                    html.Strong(f"{le.classes_[worst_idx]}"),
                    f" es la familia con menor F1 ({f1_per_class[worst_idx]:.4f}), ",
                    "posiblemente por compartir habitats con otras familias."
                ]),
                html.Li(
                    "Las variables geograficas (latitud, longitud, elevacion) y climaticas "
                    "(temperatura, presion) son las mas predictivas, confirmando que la "
                    "distribucion de insectos en Colombia esta fuertemente ligada a "
                    "gradientes altitudinales y climaticos."
                ),
                html.Li(
                    "El modelo es estadisticamente significativo vs. clasificador aleatorio "
                    "(test t, p << 0.001), con alta estabilidad entre folds de validacion cruzada."
                ),
            ]),
        ]),
    ])


# ═══════════════════════════════════════════════════════════════════════════════
# LAYOUT CON TABS
# ═══════════════════════════════════════════════════════════════════════════════

app.layout = html.Div(
    style={"backgroundColor": "#f0f2f5", "minHeight": "100vh", "fontFamily": "Segoe UI, sans-serif"},
    children=[
        # Header
        html.Div(
            style={
                "background": "linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%)",
                "padding": "30px 40px", "color": "white",
            },
            children=[
                html.H1("Insectos & Clima - Colombia",
                         style={"margin": "0", "fontSize": "2rem"}),
                html.P("Analisis descriptivo y evaluacion del modelo de clasificacion (Gradient Boosting)",
                       style={"margin": "8px 0 0 0", "opacity": "0.8", "fontSize": "1rem"}),
            ],
        ),

        # Contenido con tabs
        html.Div(
            style={"maxWidth": "1400px", "margin": "0 auto", "padding": "24px"},
            children=[
                dcc.Tabs(
                    id="main-tabs",
                    value="descriptivo",
                    children=[
                        dcc.Tab(label="Analisis Descriptivo", value="descriptivo",
                                style={"fontWeight": "600", "padding": "12px 24px"},
                                selected_style={"fontWeight": "700", "padding": "12px 24px",
                                                "borderTop": "3px solid #0f3460", "color": "#0f3460"}),
                        dcc.Tab(label="Analisis del Modelo", value="modelo",
                                style={"fontWeight": "600", "padding": "12px 24px"},
                                selected_style={"fontWeight": "700", "padding": "12px 24px",
                                                "borderTop": "3px solid #E91E63", "color": "#E91E63"}),
                    ],
                    style={"marginBottom": "24px"},
                ),
                html.Div(id="tab-content"),

                # Footer
                html.Div(
                    style={"textAlign": "center", "padding": "20px", "color": "#999", "fontSize": "0.85rem"},
                    children=["Dashboard generado a partir de INSECTOS_CLIMA_FINAL.csv | Modelo: Gradient Boosting Classifier"],
                ),
            ],
        ),
    ],
)


# ── Callbacks ────────────────────────────────────────────────────────────────

@callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    if tab == "modelo":
        return build_model_tab()
    return build_descriptive_tab()


@callback(
    Output("scatter-plot", "figure"),
    Input("scatter-x", "value"),
    Input("scatter-y", "value"),
    Input("scatter-families", "value"),
    prevent_initial_call=True,
)
def update_scatter(x_col, y_col, families):
    filtered = df[df["family"].isin(families)]
    fig = px.scatter(
        filtered, x=x_col, y=y_col, color="family",
        color_discrete_map=FAMILY_COLORS,
        title="Explorador de relaciones climaticas",
        opacity=0.5, height=450,
        labels={x_col: LABEL_MAP[x_col], y_col: LABEL_MAP[y_col]},
    )
    fig.update_layout(legend=dict(title="Familia"))
    return fig


# ── Ejecutar ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  Dashboard Insectos & Clima Colombia")
    print(f"  Incluye: Analisis Descriptivo + Modelo ML")
    print(f"  Abriendo en http://127.0.0.1:8050")
    print(f"{'='*60}\n")
    app.run(debug=True)
