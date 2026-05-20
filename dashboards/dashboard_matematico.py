"""
Dashboard: Analisis Matematico del Modelo de Clasificacion de Insectos
========================================================================
Replica completa del notebook `analisis_matematico.ipynb` en formato Dash.

Incluye:
  1.  Metricas globales (Accuracy, F1, Kappa, MCC, Log Loss, AUC)
  2.  Metricas por clase (Precision, Recall, F1, AUC)
  3.  Curvas ROC (OvR, Macro, Micro)
  4.  ROC individuales con punto optimo de Youden
  5.  Curvas Precision-Recall + Average Precision
  6.  Matrices de confusion (absoluta, normalizada, errores)
  7.  Distribucion de probabilidades predichas
  8.  Curva de calibracion + Brier Score
  9.  Validacion cruzada 10-Fold + Intervalos de confianza
  10. Permutation Importance
  11. Resumen ejecutivo e interpretacion ecologica

Ejecutar:  python3 dashboard_matematico.py
Abrir en:  http://127.0.0.1:8051
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, html, dcc
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, average_precision_score,
    cohen_kappa_score, matthews_corrcoef, log_loss,
    balanced_accuracy_score, brier_score_loss,
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from scipy import stats

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CARGA DE DATOS Y MODELO
# ═══════════════════════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

df = pd.read_csv(os.path.join(DATA_DIR, "INSECTOS_CLIMA_FINAL.csv"))
modelo = joblib.load(os.path.join(MODELS_DIR, "mejor_modelo_insectos.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler_insectos.pkl"))
le = joblib.load(os.path.join(MODELS_DIR, "label_encoder_insectos.pkl"))

FEATURE_COLS = [
    "decimalLatitude", "decimalLongitude", "elevation",
    "month", "year", "tavg", "prcp", "wspd", "pres",
]
COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

X = df[FEATURE_COLS].copy()
y = df["family"].copy()
y_encoded = le.transform(y)
n_classes = len(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded,
)

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)
y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CALCULO DE METRICAS
# ═══════════════════════════════════════════════════════════════════════════════

# --- Metricas globales ---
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
roc_auc_ovo = roc_auc_score(y_test, y_prob, multi_class="ovo", average="macro")

# --- Metricas por clase ---
prec_per_class = precision_score(y_test, y_pred, average=None)
rec_per_class = recall_score(y_test, y_pred, average=None)
f1_per_class = f1_score(y_test, y_pred, average=None)
auc_per_class = [roc_auc_score(y_test_bin[:, i], y_prob[:, i]) for i in range(n_classes)]

# --- ROC curves ---
fpr, tpr, roc_auc_dict = {}, {}, {}
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc_dict[i] = auc(fpr[i], tpr[i])

fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
roc_auc_dict["micro"] = auc(fpr["micro"], tpr["micro"])

all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
roc_auc_dict["macro"] = auc(fpr["macro"], tpr["macro"])

# --- Punto optimo de Youden (J = TPR - FPR) ---
youden = {}
for i in range(n_classes):
    j_scores = tpr[i] - fpr[i]
    best = int(np.argmax(j_scores))
    youden[i] = (fpr[i][best], tpr[i][best], j_scores[best])

# --- Precision-Recall curves ---
pr_precision, pr_recall, ap_dict = {}, {}, {}
for i in range(n_classes):
    pr_precision[i], pr_recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
    ap_dict[i] = average_precision_score(y_test_bin[:, i], y_prob[:, i])

# --- Matriz de confusion ---
cm = confusion_matrix(y_test, y_pred)
cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
total_errors = int(cm.sum() - np.trace(cm))
total_samples = int(cm.sum())

# --- Distribucion de probabilidades ---
max_probs = np.max(y_prob, axis=1)
correct_mask = y_pred == y_test

# --- Calibracion ---
cal_data = {}
for i in range(n_classes):
    prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_prob[:, i], n_bins=10, strategy="uniform")
    cal_data[i] = (prob_true, prob_pred)
brier_scores = [brier_score_loss(y_test_bin[:, i], y_prob[:, i]) for i in range(n_classes)]

# --- Validacion cruzada ---
cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv_accuracy = cross_val_score(modelo, X, y_encoded, cv=cv10, scoring="accuracy")
cv_f1 = cross_val_score(modelo, X, y_encoded, cv=cv10, scoring="f1_macro")
ci_acc = stats.t.interval(0.95, len(cv_accuracy) - 1, loc=cv_accuracy.mean(), scale=stats.sem(cv_accuracy))
ci_f1 = stats.t.interval(0.95, len(cv_f1) - 1, loc=cv_f1.mean(), scale=stats.sem(cv_f1))
t_stat, p_value = stats.ttest_1samp(cv_accuracy, 0.25)

# --- Permutation Importance ---
perm_result = permutation_importance(modelo, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)
sorted_idx = perm_result.importances_mean.argsort()[::-1]

best_idx = int(np.argmax(f1_per_class))
worst_idx = int(np.argmin(f1_per_class))

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FIGURAS
# ═══════════════════════════════════════════════════════════════════════════════

# --- Metricas por clase ---
df_metrics_class = pd.DataFrame({
    "Familia": np.tile(le.classes_, 4),
    "Valor": np.concatenate([prec_per_class, rec_per_class, f1_per_class, auc_per_class]),
    "Metrica": np.repeat(["Precision", "Recall", "F1-Score", "AUC"], n_classes),
})
fig_metrics_class = px.bar(
    df_metrics_class, x="Familia", y="Valor", color="Metrica", barmode="group",
    title="Metricas por familia de insectos",
    color_discrete_sequence=["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"],
    height=450, text_auto=".3f",
)
fig_metrics_class.update_layout(yaxis_range=[0.65, 1.0])
fig_metrics_class.update_traces(textposition="outside", textfont_size=10)

# --- ROC panel (por clase + macro/micro) ---
fig_roc = make_subplots(rows=1, cols=2, subplot_titles=[
    "Curvas ROC por familia (One-vs-Rest)",
    "Promedios Macro y Micro",
])
for i in range(n_classes):
    fig_roc.add_trace(go.Scatter(
        x=fpr[i], y=tpr[i], mode="lines",
        name=f"{le.classes_[i]} (AUC={roc_auc_dict[i]:.4f})",
        line=dict(color=COLORS[i], width=2.5),
    ), row=1, col=1)
fig_roc.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines", name="Aleatorio",
    line=dict(color="gray", dash="dash"),
), row=1, col=1)

fig_roc.add_trace(go.Scatter(
    x=fpr["micro"], y=tpr["micro"], mode="lines",
    name=f"Micro-avg (AUC={roc_auc_dict['micro']:.4f})",
    line=dict(color="#E91E63", width=3),
), row=1, col=2)
fig_roc.add_trace(go.Scatter(
    x=fpr["macro"], y=tpr["macro"], mode="lines",
    name=f"Macro-avg (AUC={roc_auc_dict['macro']:.4f})",
    line=dict(color="#3F51B5", width=3, dash="dash"),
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
fig_roc.update_layout(height=480, legend=dict(font=dict(size=10)))
fig_roc.update_xaxes(title_text="FPR")
fig_roc.update_yaxes(title_text="TPR")

# --- ROC individuales con punto de Youden ---
fig_roc_ind = make_subplots(rows=2, cols=2, subplot_titles=list(le.classes_))
for i in range(n_classes):
    row, col = divmod(i, 2)
    r_, g_, b_ = int(COLORS[i][1:3], 16), int(COLORS[i][3:5], 16), int(COLORS[i][5:7], 16)
    fig_roc_ind.add_trace(go.Scatter(
        x=fpr[i], y=tpr[i], fill="tozeroy", mode="lines",
        name=f"AUC={roc_auc_dict[i]:.4f}",
        line=dict(color=COLORS[i], width=2.5),
        fillcolor=f"rgba({r_},{g_},{b_},0.15)",
        showlegend=False,
    ), row=row + 1, col=col + 1)
    fig_roc_ind.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
        line=dict(color="gray", dash="dash"),
    ), row=row + 1, col=col + 1)
    fx, fy, j_val = youden[i]
    fig_roc_ind.add_trace(go.Scatter(
        x=[fx], y=[fy], mode="markers",
        marker=dict(color="red", size=14, symbol="star"),
        name=f"J={j_val:.3f}", showlegend=False,
        hovertemplate=f"Punto optimo Youden<br>FPR={fx:.3f}<br>TPR={fy:.3f}<br>J={j_val:.3f}",
    ), row=row + 1, col=col + 1)
fig_roc_ind.update_layout(height=650, title_text="Curvas ROC individuales con punto optimo de Youden")
fig_roc_ind.update_xaxes(title_text="FPR")
fig_roc_ind.update_yaxes(title_text="TPR")

# --- Precision-Recall curves ---
fig_pr = make_subplots(rows=1, cols=2, subplot_titles=[
    "Curvas Precision-Recall por familia",
    "Con area sombreada (AP)",
])
for i in range(n_classes):
    fig_pr.add_trace(go.Scatter(
        x=pr_recall[i], y=pr_precision[i], mode="lines",
        name=f"{le.classes_[i]} (AP={ap_dict[i]:.4f})",
        line=dict(color=COLORS[i], width=2.5),
    ), row=1, col=1)
fig_pr.add_hline(y=0.25, line_dash="dash", line_color="gray",
                 annotation_text="Baseline (0.25)", row=1, col=1)

for i in range(n_classes):
    r_, g_, b_ = int(COLORS[i][1:3], 16), int(COLORS[i][3:5], 16), int(COLORS[i][5:7], 16)
    fig_pr.add_trace(go.Scatter(
        x=pr_recall[i], y=pr_precision[i], fill="tozeroy", mode="lines",
        name=f"{le.classes_[i]} (AP={ap_dict[i]:.4f})",
        line=dict(color=COLORS[i], width=1.5),
        fillcolor=f"rgba({r_},{g_},{b_},0.15)",
        showlegend=False,
    ), row=1, col=2)

fig_pr.update_layout(height=480)
fig_pr.update_xaxes(title_text="Recall")
fig_pr.update_yaxes(title_text="Precision", range=[0, 1.05])

# --- Matrices de confusion ---
fig_cm = px.imshow(
    cm, text_auto=True, x=le.classes_, y=le.classes_,
    color_continuous_scale="Blues", title="Matriz de confusion (absoluta)",
    labels={"x": "Prediccion", "y": "Real", "color": "Conteo"}, height=450,
)
fig_cm_norm = px.imshow(
    cm_norm, text_auto=".3f", x=le.classes_, y=le.classes_,
    color_continuous_scale="Blues", title="Matriz normalizada (Recall)",
    labels={"x": "Prediccion", "y": "Real", "color": "Proporcion"},
    zmin=0, zmax=1, height=450,
)
cm_errors = cm.copy().astype(float)
np.fill_diagonal(cm_errors, 0)
fig_cm_err = px.imshow(
    cm_errors, text_auto=".0f", x=le.classes_, y=le.classes_,
    color_continuous_scale="Reds", title="Matriz de errores (off-diagonal)",
    labels={"x": "Prediccion", "y": "Real", "color": "Errores"}, height=450,
)

# --- Confianza del modelo ---
fig_confidence = make_subplots(
    rows=1, cols=3,
    subplot_titles=[
        "Histograma: correctas vs incorrectas",
        "Boxplot por resultado",
        "Prob. promedio por clase real",
    ],
)
fig_confidence.add_trace(go.Histogram(
    x=max_probs[correct_mask], name="Correctas",
    marker_color="green", opacity=0.6, nbinsx=30,
    histnorm="probability density",
), row=1, col=1)
fig_confidence.add_trace(go.Histogram(
    x=max_probs[~correct_mask], name="Incorrectas",
    marker_color="red", opacity=0.6, nbinsx=30,
    histnorm="probability density",
), row=1, col=1)

fig_confidence.add_trace(go.Box(
    y=max_probs[correct_mask], name="Correctas",
    marker_color="green", showlegend=False,
), row=1, col=2)
fig_confidence.add_trace(go.Box(
    y=max_probs[~correct_mask], name="Incorrectas",
    marker_color="red", showlegend=False,
), row=1, col=2)

for i in range(n_classes):
    mask = y_test == i
    means_cls = y_prob[mask].mean(axis=0)
    fig_confidence.add_trace(go.Bar(
        x=le.classes_, y=means_cls, name=f"Real: {le.classes_[i]}",
        marker_color=COLORS[i], opacity=0.8,
    ), row=1, col=3)

fig_confidence.update_layout(height=450, barmode="overlay")
fig_confidence.update_xaxes(title_text="Probabilidad maxima", row=1, col=1)
fig_confidence.update_yaxes(title_text="Densidad", row=1, col=1)
fig_confidence.update_yaxes(title_text="Probabilidad maxima", row=1, col=2)
fig_confidence.update_yaxes(title_text="Probabilidad promedio", row=1, col=3)

# --- Calibracion ---
fig_cal = go.Figure()
for i in range(n_classes):
    prob_true, prob_pred = cal_data[i]
    fig_cal.add_trace(go.Scatter(
        x=prob_pred, y=prob_true, mode="lines+markers",
        name=f"{le.classes_[i]} (Brier={brier_scores[i]:.4f})",
        line=dict(color=COLORS[i], width=2), marker=dict(size=8, symbol="square"),
    ))
fig_cal.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines",
    name="Calibracion perfecta", line=dict(color="black", dash="dash"),
))
fig_cal.update_layout(
    title="Curva de calibracion por familia",
    xaxis_title="Probabilidad predicha (promedio por bin)",
    yaxis_title="Fraccion de positivos reales",
    height=500, xaxis_range=[-0.02, 1.02], yaxis_range=[-0.02, 1.02],
)

# --- Validacion cruzada ---
fig_cv = make_subplots(rows=1, cols=2, subplot_titles=[
    f"Accuracy por Fold (media={cv_accuracy.mean():.4f})",
    f"F1-Macro por Fold (media={cv_f1.mean():.4f})",
])
fig_cv.add_trace(go.Bar(
    x=list(range(1, 11)), y=cv_accuracy, marker_color="steelblue",
    name="Accuracy", text=[f"{v:.3f}" for v in cv_accuracy], textposition="outside",
), row=1, col=1)
fig_cv.add_hline(y=cv_accuracy.mean(), line_dash="dash", line_color="red", row=1, col=1)
fig_cv.add_hrect(y0=ci_acc[0], y1=ci_acc[1], fillcolor="red", opacity=0.1, line_width=0, row=1, col=1)

fig_cv.add_trace(go.Bar(
    x=list(range(1, 11)), y=cv_f1, marker_color="#4CAF50",
    name="F1-Macro", text=[f"{v:.3f}" for v in cv_f1], textposition="outside",
), row=1, col=2)
fig_cv.add_hline(y=cv_f1.mean(), line_dash="dash", line_color="red", row=1, col=2)
fig_cv.add_hrect(y0=ci_f1[0], y1=ci_f1[1], fillcolor="red", opacity=0.1, line_width=0, row=1, col=2)

fig_cv.update_layout(height=450, showlegend=False)
fig_cv.update_xaxes(title_text="Fold", dtick=1)

# --- Feature importance ---
fig_importance = make_subplots(rows=1, cols=2, subplot_titles=[
    "Importancia del modelo (Gini)",
    "Permutation Importance (30 repeticiones)",
])
imp_model = modelo.feature_importances_
idx_gini = np.argsort(imp_model)
idx_perm = perm_result.importances_mean.argsort()

fig_importance.add_trace(go.Bar(
    y=[FEATURE_COLS[i] for i in idx_gini],
    x=imp_model[idx_gini], orientation="h",
    marker_color="steelblue", name="Gini",
    text=[f"{v:.3f}" for v in imp_model[idx_gini]], textposition="outside",
), row=1, col=1)

fig_importance.add_trace(go.Bar(
    y=[FEATURE_COLS[i] for i in idx_perm],
    x=perm_result.importances_mean[idx_perm],
    error_x=dict(type="data", array=perm_result.importances_std[idx_perm]),
    orientation="h", marker_color="#4CAF50", name="Permutation",
), row=1, col=2)

fig_importance.update_layout(height=450, showlegend=False)
fig_importance.update_xaxes(title_text="Importancia (Gini)", row=1, col=1)
fig_importance.update_xaxes(title_text="Disminucion en Accuracy", row=1, col=2)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. APP DASH
# ═══════════════════════════════════════════════════════════════════════════════

app = Dash(__name__)
app.title = "Analisis Matematico - Modelo de Insectos"

# --- Estilos ---
CARD = {
    "backgroundColor": "#ffffff",
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "20px",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
}
KPI_CARD = {
    "backgroundColor": "#ffffff",
    "borderRadius": "12px",
    "padding": "16px 20px",
    "textAlign": "center",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
    "flex": "1",
    "minWidth": "150px",
}
SECTION = {
    "fontSize": "1.15rem",
    "fontWeight": "700",
    "color": "#1a1a2e",
    "margin": "30px 0 16px 0",
    "paddingBottom": "10px",
    "borderBottom": "3px solid #E91E63",
}
FORMULA = {
    "backgroundColor": "#f8f9fa",
    "padding": "14px 20px",
    "borderLeft": "4px solid #E91E63",
    "fontFamily": "Georgia, serif",
    "fontSize": "0.95rem",
    "color": "#333",
    "marginBottom": "12px",
    "borderRadius": "4px",
    "lineHeight": "1.8",
}


def kpi(value, label, color):
    return html.Div(style={**KPI_CARD, "borderTop": f"4px solid {color}"}, children=[
        html.Div(value, style={"fontSize": "1.7rem", "fontWeight": "700", "color": color}),
        html.Div(label, style={"color": "#666", "fontSize": "0.8rem", "marginTop": "4px"}),
    ])


app.layout = html.Div(
    style={"backgroundColor": "#f0f2f5", "minHeight": "100vh", "fontFamily": "Segoe UI, sans-serif"},
    children=[
        # Header
        html.Div(
            style={
                "background": "linear-gradient(135deg, #880E4F 0%, #AD1457 50%, #E91E63 100%)",
                "padding": "36px 40px", "color": "white",
            },
            children=[
                html.H1("Analisis Matematico del Modelo",
                        style={"margin": "0", "fontSize": "2.1rem"}),
                html.P(
                    "Curvas ROC, AUC, Precision-Recall y metricas estadisticas | "
                    "Gradient Boosting Classifier | 4 familias de insectos",
                    style={"margin": "8px 0 0 0", "opacity": "0.9", "fontSize": "1rem"},
                ),
            ],
        ),

        # Contenido
        html.Div(
            style={"maxWidth": "1400px", "margin": "0 auto", "padding": "28px"},
            children=[

                # ──────────────────────────────────────────────────────
                # 1. KPIs del modelo
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="1. Rendimiento global del modelo"),
                html.Div(
                    style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "24px"},
                    children=[
                        kpi(f"{acc:.2%}", "Accuracy", "#2196F3"),
                        kpi(f"{bal_acc:.4f}", "Balanced Accuracy", "#03A9F4"),
                        kpi(f"{f1_mac:.4f}", "F1-Score (macro)", "#4CAF50"),
                        kpi(f"{kappa:.4f}", "Cohen's Kappa", "#FF9800"),
                        kpi(f"{mcc:.4f}", "MCC (Matthews)", "#9C27B0"),
                        kpi(f"{roc_auc_ovr:.4f}", "ROC AUC (OvR)", "#E91E63"),
                        kpi(f"{ll:.4f}", "Log Loss", "#607D8B"),
                    ],
                ),

                # Definiciones matematicas
                html.Div(style=CARD, children=[
                    html.H3("Definiciones matematicas", style={"marginTop": 0, "color": "#333"}),
                    html.Div(style=FORMULA, children=[
                        html.Div("Accuracy = (TP + TN) / (TP + TN + FP + FN)"),
                        html.Div("Precision = TP / (TP + FP)"),
                        html.Div("Recall (Sensibilidad) = TP / (TP + FN)"),
                        html.Div("F1-Score = 2 x (Precision x Recall) / (Precision + Recall)"),
                        html.Div("Cohen's Kappa = (p_o - p_e) / (1 - p_e)"),
                        html.Div("MCC: Coeficiente de correlacion [-1, +1], +1 = perfecto"),
                        html.Div("Log Loss = -(1/N) * sum[y_ic * log(p_ic)]"),
                    ]),
                    html.Div(style={"marginTop": "16px", "color": "#555", "lineHeight": "1.7"}, children=[
                        html.Strong("Interpretacion: "),
                        f"Kappa = {kappa:.4f} ({'casi perfecta' if kappa > 0.8 else 'sustancial' if kappa > 0.6 else 'moderada'}), ",
                        f"MCC = {mcc:.4f} ({'fuerte' if mcc > 0.7 else 'moderada' if mcc > 0.5 else 'debil'}), ",
                        f"Log Loss actual = {ll:.4f} (baseline aleatorio 4 clases = {-np.log(0.25):.4f}).",
                    ]),
                ]),

                # Tabla metricas completa
                html.Div(style=CARD, children=[
                    html.H3("Tabla de metricas completa", style={"marginTop": 0}),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "24px"},
                        children=[
                            # Globales
                            html.Div([
                                html.H4("Globales", style={"color": "#555", "marginTop": 0}),
                                html.Table(
                                    style={"width": "100%", "borderCollapse": "collapse"},
                                    children=[html.Tbody([
                                        html.Tr([
                                            html.Td(name, style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "fontWeight": "500"}),
                                            html.Td(f"{val:.4f}", style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "textAlign": "right", "fontFamily": "monospace"}),
                                        ]) for name, val in [
                                            ("Accuracy", acc),
                                            ("Balanced Accuracy", bal_acc),
                                            ("Precision (macro)", prec_mac),
                                            ("Recall (macro)", rec_mac),
                                            ("F1-Score (macro)", f1_mac),
                                            ("F1-Score (weighted)", f1_wei),
                                            ("Cohen's Kappa", kappa),
                                            ("MCC (Matthews)", mcc),
                                            ("Log Loss", ll),
                                            ("ROC AUC (OvR macro)", roc_auc_ovr),
                                            ("ROC AUC (OvO macro)", roc_auc_ovo),
                                        ]
                                    ])],
                                ),
                            ]),
                            # Por clase
                            html.Div([
                                html.H4("Por familia", style={"color": "#555", "marginTop": 0}),
                                html.Table(
                                    style={"width": "100%", "borderCollapse": "collapse"},
                                    children=[
                                        html.Thead(html.Tr([
                                            html.Th(h, style={
                                                "textAlign": "left" if h == "Familia" else "right",
                                                "padding": "8px 12px", "borderBottom": "2px solid #ddd",
                                            }) for h in ["Familia", "Precision", "Recall", "F1", "AUC"]
                                        ])),
                                        html.Tbody([
                                            html.Tr([
                                                html.Td(le.classes_[i], style={"padding": "8px 12px", "borderBottom": "1px solid #eee", "fontWeight": "600", "color": COLORS[i]}),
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

                # ──────────────────────────────────────────────────────
                # 2. Metricas por clase
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="2. Metricas por clase"),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_metrics_class)]),

                # ──────────────────────────────────────────────────────
                # 3. Curvas ROC
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="3. Curvas ROC (Receiver Operating Characteristic)"),
                html.Div(style=CARD, children=[
                    html.Div(style=FORMULA, children=[
                        html.Div("TPR = TP / (TP + FN)"),
                        html.Div("FPR = FP / (FP + TN)"),
                        html.Div("AUC = 1.0 perfecto | AUC = 0.5 aleatorio | AUC > 0.9 excelente"),
                    ]),
                    html.P(
                        "La curva ROC grafica TPR vs FPR a diferentes umbrales de decision. "
                        "Para multiclase se usa One-vs-Rest: una curva por clase tratandola como positiva.",
                        style={"color": "#555", "lineHeight": "1.6", "marginBottom": 0},
                    ),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_roc)]),

                # ──────────────────────────────────────────────────────
                # 4. ROC individuales
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="4. ROC individuales con punto optimo de Youden"),
                html.Div(style=CARD, children=[
                    html.P([
                        "El ",
                        html.Strong("estadistico J de Youden"),
                        " (J = TPR - FPR) identifica el umbral optimo que maximiza la diferencia "
                        "entre verdaderos positivos y falsos positivos. Las estrellas rojas marcan ese punto.",
                    ], style={"color": "#555", "lineHeight": "1.6", "margin": 0}),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_roc_ind)]),

                # ──────────────────────────────────────────────────────
                # 5. Precision-Recall
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="5. Curvas Precision-Recall"),
                html.Div(style=CARD, children=[
                    html.Div(style=FORMULA, children=[
                        html.Div("AP = sum[(R_n - R_{n-1}) * P_n]"),
                        html.Div("Baseline aleatorio (4 clases balanceadas) = 0.25"),
                    ]),
                    html.P(
                        "La curva PR se enfoca en Precision vs Recall. Es especialmente util con "
                        "clases desbalanceadas, pero tambien informativa para datasets balanceados.",
                        style={"color": "#555", "lineHeight": "1.6", "marginBottom": 0},
                    ),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_pr)]),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.Strong(f"Mean AP: {np.mean(list(ap_dict.values())):.4f}"),
                    html.Span(" | ", style={"margin": "0 12px"}),
                    html.Span(
                        " | ".join([f"{le.classes_[i]}: AP={ap_dict[i]:.4f}" for i in range(n_classes)]),
                        style={"color": "#555"},
                    ),
                ]),

                # ──────────────────────────────────────────────────────
                # 6. Matrices de confusion
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="6. Matrices de confusion"),
                html.Div(
                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "16px"},
                    children=[
                        html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm)]),
                        html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm_norm)]),
                        html.Div(style=CARD, children=[dcc.Graph(figure=fig_cm_err)]),
                    ],
                ),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.Div(style={"display": "flex", "gap": "30px", "flexWrap": "wrap"}, children=[
                        html.Span([
                            html.Strong("Total aciertos: "),
                            f"{np.trace(cm)}/{total_samples} ({np.trace(cm)/total_samples*100:.1f}%)",
                        ], style={"color": "green"}),
                        html.Span([
                            html.Strong("Total errores: "),
                            f"{total_errors}/{total_samples} ({total_errors/total_samples*100:.1f}%)",
                        ], style={"color": "red"}),
                    ]),
                ]),

                # ──────────────────────────────────────────────────────
                # 7. Distribucion de confianza
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="7. Distribucion de probabilidades predichas"),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_confidence)]),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.Div(style={"display": "flex", "gap": "30px", "flexWrap": "wrap"}, children=[
                        html.Span([
                            html.Strong("Confianza promedio (correctas): "),
                            f"{max_probs[correct_mask].mean():.4f}",
                        ], style={"color": "green", "fontWeight": "500"}),
                        html.Span([
                            html.Strong("Confianza promedio (incorrectas): "),
                            f"{max_probs[~correct_mask].mean():.4f}",
                        ], style={"color": "red", "fontWeight": "500"}),
                        html.Span([
                            html.Strong("Mediana (correctas): "),
                            f"{np.median(max_probs[correct_mask]):.4f}",
                        ]),
                        html.Span([
                            html.Strong("Mediana (incorrectas): "),
                            f"{np.median(max_probs[~correct_mask]):.4f}",
                        ]),
                    ]),
                ]),

                # ──────────────────────────────────────────────────────
                # 8. Calibracion
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="8. Curva de calibracion"),
                html.Div(style=CARD, children=[
                    html.P([
                        "Un modelo bien calibrado sigue la diagonal: cuando dice '80% probabilidad', "
                        "realmente acierta el 80% de las veces. El ",
                        html.Strong("Brier Score"),
                        " (menor = mejor, 0 = perfecto) cuantifica esta calibracion.",
                    ], style={"color": "#555", "lineHeight": "1.6", "margin": 0}),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_cal)]),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.H4("Brier Score por clase", style={"marginTop": 0, "color": "#555"}),
                    html.Div(
                        style={"display": "flex", "gap": "20px", "flexWrap": "wrap"},
                        children=[
                            html.Div([
                                html.Span(f"{le.classes_[i]}: ", style={"fontWeight": "600", "color": COLORS[i]}),
                                html.Span(f"{brier_scores[i]:.4f}", style={"fontFamily": "monospace"}),
                            ]) for i in range(n_classes)
                        ],
                    ),
                ]),

                # ──────────────────────────────────────────────────────
                # 9. Validacion cruzada
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="9. Validacion cruzada estratificada (10-Fold)"),
                html.Div(style=CARD, children=[
                    html.P(
                        "Se usa validacion cruzada con 10 folds para evaluar la estabilidad del "
                        "modelo. Los intervalos de confianza al 95% se calculan via distribucion t de Student.",
                        style={"color": "#555", "lineHeight": "1.6", "margin": 0},
                    ),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_cv)]),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"}, children=[
                        html.Div([
                            html.H4("Accuracy", style={"marginTop": 0, "color": "#2196F3"}),
                            html.Div([html.Strong("Media: "), f"{cv_accuracy.mean():.4f}"]),
                            html.Div([html.Strong("Std: "), f"{cv_accuracy.std():.4f}"]),
                            html.Div([html.Strong("IC 95%: "), f"[{ci_acc[0]:.4f}, {ci_acc[1]:.4f}]"]),
                        ]),
                        html.Div([
                            html.H4("F1-Macro", style={"marginTop": 0, "color": "#4CAF50"}),
                            html.Div([html.Strong("Media: "), f"{cv_f1.mean():.4f}"]),
                            html.Div([html.Strong("Std: "), f"{cv_f1.std():.4f}"]),
                            html.Div([html.Strong("IC 95%: "), f"[{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]"]),
                        ]),
                    ]),
                    html.Hr(style={"margin": "16px 0"}),
                    html.Div([
                        html.H4("Test t vs clasificador aleatorio (accuracy = 0.25)", style={"marginTop": 0, "color": "#555"}),
                        html.Div([html.Strong("t-statistic: "), f"{t_stat:.4f}"]),
                        html.Div([html.Strong("p-value: "), f"{p_value:.2e}"]),
                        html.Div(
                            "El modelo es estadisticamente significativo (p << 0.001)" if p_value < 0.001
                            else "No significativo",
                            style={"color": "green" if p_value < 0.001 else "red", "fontWeight": "700", "marginTop": "6px"},
                        ),
                    ]),
                ]),

                # ──────────────────────────────────────────────────────
                # 10. Permutation importance
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="10. Importancia de variables"),
                html.Div(style=CARD, children=[
                    html.P(
                        "La Permutation Importance mide cuanto empeora el modelo al mezclar "
                        "aleatoriamente los valores de una variable. Mas robusta que feature_importances_ "
                        "del arbol porque no depende de la estructura interna.",
                        style={"color": "#555", "lineHeight": "1.6", "margin": 0},
                    ),
                ]),
                html.Div(style=CARD, children=[dcc.Graph(figure=fig_importance)]),
                html.Div(style={**CARD, "padding": "16px 24px"}, children=[
                    html.H4("Ranking completo (Permutation)", style={"marginTop": 0, "color": "#555"}),
                    html.Table(
                        style={"width": "100%", "maxWidth": "600px", "borderCollapse": "collapse"},
                        children=[html.Tbody([
                            html.Tr([
                                html.Td(f"{rank+1}.", style={"padding": "6px 10px", "fontWeight": "700", "color": "#999"}),
                                html.Td(FEATURE_COLS[sorted_idx[rank]], style={"padding": "6px 10px", "fontWeight": "600"}),
                                html.Td(
                                    f"{perm_result.importances_mean[sorted_idx[rank]]:.4f} +/- {perm_result.importances_std[sorted_idx[rank]]:.4f}",
                                    style={"padding": "6px 10px", "fontFamily": "monospace", "textAlign": "right"},
                                ),
                            ]) for rank in range(len(FEATURE_COLS))
                        ])],
                    ),
                ]),

                # ──────────────────────────────────────────────────────
                # 11. Resumen ejecutivo
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="11. Resumen ejecutivo"),
                html.Div(style={**CARD, "padding": "24px 28px"}, children=[
                    html.H3("Rendimiento general", style={"marginTop": 0}),
                    html.Ul(style={"lineHeight": "1.9", "color": "#444"}, children=[
                        html.Li([html.Strong("Algoritmo: "), "Gradient Boosting Classifier (lr=0.2, max_depth=7, n_estimators=200)"]),
                        html.Li([html.Strong(f"Accuracy: "), f"{acc:.4f} | IC 95%: [{ci_acc[0]:.4f}, {ci_acc[1]:.4f}]"]),
                        html.Li([html.Strong(f"F1-Macro: "), f"{f1_mac:.4f} | IC 95%: [{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]"]),
                        html.Li([html.Strong("Cohen's Kappa: "), f"{kappa:.4f} (concordancia {'casi perfecta' if kappa > 0.8 else 'sustancial' if kappa > 0.6 else 'moderada'})"]),
                        html.Li([html.Strong("MCC: "), f"{mcc:.4f}"]),
                        html.Li([html.Strong("Log Loss: "), f"{ll:.4f} (baseline aleatorio: {-np.log(0.25):.4f})"]),
                        html.Li([html.Strong("Mejor clasificada: "), f"{le.classes_[best_idx]} (F1 = {f1_per_class[best_idx]:.4f})"]),
                        html.Li([html.Strong("Peor clasificada: "), f"{le.classes_[worst_idx]} (F1 = {f1_per_class[worst_idx]:.4f})"]),
                        html.Li([html.Strong("Significancia estadistica: "), f"p = {p_value:.2e} (modelo significativamente mejor que el azar)"]),
                    ]),
                ]),

                # ──────────────────────────────────────────────────────
                # 12. Interpretacion ecologica
                # ──────────────────────────────────────────────────────
                html.Div(style=SECTION, children="12. Interpretacion ecologica"),
                html.Div(style={**CARD, "padding": "24px 28px"}, children=[
                    html.Ul(style={"lineHeight": "1.9", "color": "#444"}, children=[
                        html.Li([
                            html.Strong("Formicidae y Scarabaeidae "),
                            "son las familias mejor clasificadas, lo que sugiere nichos ecologicos mas "
                            "diferenciados (elevacion, temperatura y ubicacion geografica distintas).",
                        ]),
                        html.Li([
                            html.Strong("Baetidae y Chironomidae "),
                            "se confunden mas entre si, posiblemente porque ambas son familias acuaticas "
                            "que comparten habitats similares (rios y cuerpos de agua a elevaciones medias).",
                        ]),
                        html.Li(
                            "Las variables geograficas (latitud, longitud, elevacion) y climaticas "
                            "(temperatura, presion) son las mas predictivas, confirmando que la "
                            "distribucion de insectos en Colombia esta fuertemente ligada a gradientes "
                            "altitudinales y climaticos."
                        ),
                        html.Li(
                            "El modelo es estadisticamente significativo vs clasificador aleatorio "
                            "(test t, p << 0.001), con alta estabilidad entre folds de validacion cruzada."
                        ),
                    ]),
                ]),

                # Footer
                html.Div(
                    style={"textAlign": "center", "padding": "24px", "color": "#999", "fontSize": "0.85rem"},
                    children=[
                        "Dashboard generado a partir de INSECTOS_CLIMA_FINAL.csv | ",
                        "Modelo: Gradient Boosting Classifier | ",
                        f"Test set: {X_test.shape[0]} muestras | ",
                        f"Clases: {', '.join(le.classes_)}",
                    ],
                ),
            ],
        ),
    ],
)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. EJECUTAR
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{'='*65}")
    print(f"  Dashboard: Analisis Matematico del Modelo de Insectos")
    print(f"  Secciones: Metricas, ROC, PR, Matrices, Calibracion, CV, Importancia")
    print(f"  Abriendo en http://127.0.0.1:8051")
    print(f"{'='*65}\n")
    app.run(debug=False, host="127.0.0.1", port=8051)
