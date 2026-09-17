"""
dashboard.py
=============
Dashboard Streamlit — restitution visuelle du système de détection
d'anomalies financières.

Consomme uniquement l'API FastAPI (jamais la base de données directement) :
c'est exactement le rôle prévu pour lui dans le schéma d'architecture —
"Restitution", en aval de l'API.

Direction visuelle : poste de surveillance financière — fond sombre,
chiffres en monospace comme un instrument de mesure, un seul accent
(ambre) réservé aux signaux de risque, un accent calme (sarcelle) pour
les états normaux/confirmés. Volontairement distinct des couleurs
Symphonia (navy/or) utilisées sur les slides — un choix d'identité propre
à cet outil.

Usage :
    streamlit run scripts/dashboard.py
    (lancé automatiquement par le service "dashboard" du docker-compose,
    accessible sur http://localhost:8501)

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""
import os
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(
    page_title="Surveillance financière — Symphonia",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Palette & typographie
# ============================================================
INK = "#0B0E14"        # fond
SURFACE = "#131822"    # cartes / panneaux
BORDER = "#242B38"     # filets
TEXT = "#E8EAED"       # texte principal
MUTED = "#7C8494"      # texte secondaire
AMBER = "#E8A33D"      # signal — risque, anomalie
TEAL = "#4FD1C5"       # signal — normal, confirmé
RED = "#E5484D"        # signal — critique (retards les plus graves)

CHART_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", color=TEXT, size=13),
        colorway=[AMBER, TEAL, MUTED],
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        margin=dict(l=10, r=10, t=40, b=10),
    )
)

# ============================================================
# CSS
# ============================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

h1, h2, h3, h4 {{
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
}}

[data-testid="stAppViewContainer"] {{
    background-color: {INK};
}}
[data-testid="stHeader"] {{
    background-color: transparent;
}}

[data-testid="stSidebar"] {{
    background-color: {SURFACE};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

.hq-header {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid {BORDER};
    padding-bottom: 18px;
    margin-bottom: 28px;
}}
.hq-header .hq-status {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    color: {TEAL};
    letter-spacing: 0.02em;
}}
.hq-header .hq-status.hq-down {{ color: {RED}; }}
.hq-header .hq-dot {{
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    background: currentColor;
    margin-right: 7px;
}}
.hq-header .hq-time {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    color: {MUTED};
}}
.hq-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 28px;
    font-weight: 600;
    color: {TEXT};
    margin: 6px 0 2px 0;
}}
.hq-subtitle {{
    font-family: 'Inter', sans-serif;
    font-size: 14.5px;
    color: {MUTED};
    margin-bottom: 4px;
}}

.hq-stat {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid var(--tone, {MUTED});
    border-radius: 4px;
    padding: 16px 18px;
}}
.hq-stat .hq-stat-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 30px;
    font-weight: 600;
    color: {TEXT};
    line-height: 1.1;
}}
.hq-stat .hq-stat-label {{
    font-family: 'Inter', sans-serif;
    font-size: 12.5px;
    color: {MUTED};
    margin-top: 6px;
}}

.hq-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 20px 22px;
}}

.hq-error {{
    background: {SURFACE};
    border: 1px solid #4A2530;
    border-left: 3px solid {RED};
    border-radius: 4px;
    padding: 16px 18px;
    font-family: 'Inter', sans-serif;
    color: {TEXT};
}}
.hq-error .hq-error-title {{
    color: {RED};
    font-weight: 600;
    margin-bottom: 4px;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 28px;
    border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    font-size: 14.5px;
    color: {MUTED};
    background-color: transparent;
    padding: 0 0 12px 0;
}}
.stTabs [aria-selected="true"] {{
    color: {TEXT} !important;
    border-bottom: 2px solid {AMBER} !important;
}}

.stButton button {{
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    background-color: {AMBER};
    color: {INK};
    border: none;
    border-radius: 4px;
}}
.stButton button:hover {{
    background-color: #F2B25A;
    color: {INK};
}}

[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {{
    font-family: 'JetBrains Mono', monospace;
    background-color: {INK};
    border: 1px solid {BORDER};
    color: {TEXT};
}}

hr {{ border-color: {BORDER}; }}
</style>
""", unsafe_allow_html=True)


def stat_block(label: str, value: str, tone: str = MUTED):
    """Bloc statistique en HTML custom (plus de contrôle que st.metric)."""
    st.markdown(f"""
    <div class="hq-stat" style="--tone: {tone};">
        <div class="hq-stat-value">{value}</div>
        <div class="hq-stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def themed_chart(fig: go.Figure) -> go.Figure:
    fig.update_layout(template=CHART_TEMPLATE)
    return fig


# ============================================================
# Authentification
# ============================================================
if "token" not in st.session_state:
    st.session_state.token = None


def login(username: str, password: str) -> bool:
    try:
        response = requests.post(
            f"{API_URL}/token",
            data={"username": username, "password": password},
            timeout=5,
        )
    except requests.exceptions.RequestException as e:
        st.sidebar.error(f"API injoignable ({API_URL}) : {e}")
        return False

    if response.status_code == 200:
        st.session_state.token = response.json()["access_token"]
        return True
    st.sidebar.error("Identifiants incorrects.")
    return False


def api_get(path: str, params: dict = None):
    """Retourne le JSON de la réponse, ou None si l'appel échoue (l'erreur est
    affichée à l'endroit de l'appel, sans bloquer le reste de la page — un
    échec sur un onglet ne doit pas empêcher les autres de s'afficher)."""
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    try:
        response = requests.get(f"{API_URL}{path}", headers=headers, params=params, timeout=10)
    except requests.exceptions.RequestException as e:
        show_api_error(f"API injoignable ({API_URL})", str(e))
        return None
    if response.status_code == 401:
        st.session_state.token = None
        st.warning("Session expirée — reconnecte-toi dans la barre latérale.")
        st.stop()
    if response.status_code >= 500:
        show_api_error(f"Erreur serveur sur {path}", "La base de données est peut-être indisponible. Vérifie que docker-compose est bien lancé.")
        return None
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    """Même logique que api_get : None en cas d'échec plutôt qu'un arrêt global."""
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    try:
        response = requests.post(f"{API_URL}{path}", headers=headers, json=payload, timeout=10)
    except requests.exceptions.RequestException as e:
        show_api_error(f"API injoignable ({API_URL})", str(e))
        return None
    if response.status_code == 401:
        st.session_state.token = None
        st.warning("Session expirée — reconnecte-toi dans la barre latérale.")
        st.stop()
    if response.status_code >= 500:
        show_api_error(f"Erreur serveur sur {path}", "La base de données est peut-être indisponible. Vérifie que docker-compose est bien lancé.")
        return None
    response.raise_for_status()
    return response.json()


def show_api_error(title: str, detail: str):
    st.markdown(f"""
    <div class="hq-error">
        <div class="hq-error-title">{title}</div>
        <div>{detail}</div>
    </div>
    """, unsafe_allow_html=True)


with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Grotesk',sans-serif; font-size:19px; font-weight:600; letter-spacing:-0.01em;">
        ◈ Symphonia
    </div>
    <div style="font-family:'Inter',sans-serif; font-size:12.5px; color:#7C8494; margin-bottom:22px;">
        Surveillance financière
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.token is None:
        username = st.text_input("Utilisateur")
        password = st.text_input("Mot de passe", type="password")
        if st.button("Se connecter", use_container_width=True):
            if login(username, password):
                st.rerun()
    else:
        st.markdown(f'<span style="color:{TEAL}; font-family:JetBrains Mono, monospace; font-size:12.5px;">● session active</span>', unsafe_allow_html=True)
        st.write("")
        if st.button("Se déconnecter", use_container_width=True):
            st.session_state.token = None
            st.rerun()

if st.session_state.token is None:
    st.markdown("""
    <div class="hq-title">Détection de fraude et d'anomalies financières</div>
    <div class="hq-subtitle">Connecte-toi dans la barre latérale pour accéder au poste de surveillance.</div>
    """, unsafe_allow_html=True)
    st.stop()

# ============================================================
# Bandeau d'en-tête
# ============================================================
try:
    health = api_get("/health")
    is_healthy = health.get("status") == "healthy"
except Exception:
    is_healthy = False
    health = {}

status_class = "" if is_healthy else "hq-down"
status_text = "SYSTÈME OPÉRATIONNEL" if is_healthy else "SYSTÈME INDISPONIBLE"

st.markdown(f"""
<div class="hq-header">
    <div>
        <span class="hq-status {status_class}"><span class="hq-dot"></span>{status_text}</span>
        <div class="hq-title">Détection de fraude et d'anomalies financières</div>
        <div class="hq-subtitle">Application au contexte du cabinet de conseil IT Symphonia</div>
    </div>
    <div class="hq-time">{datetime.now().strftime('%d/%m/%Y · %H:%M')}</div>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_anomalies, tab_overdue, tab_predict, tab_experiment = st.tabs(
    ["Vue d'ensemble", "Anomalies détectées", "Factures en retard", "Tester une transaction", "🧪 Expérimentation"]
)

# ------------------------------------------------------------
# Onglet 1 — Vue d'ensemble
# ------------------------------------------------------------
with tab_overview:
    c1, c2, c3 = st.columns(3)
    with c1:
        stat_block("MODÈLES CHARGÉS", str(len(health.get("models_loaded", []))), TEAL)
    with c2:
        manquants = health.get("models_missing", [])
        stat_block("ARTEFACTS MANQUANTS", str(len(manquants)), AMBER if manquants else TEAL)
    with c3:
        stat_block("STATUT API", "OK" if is_healthy else "HS", TEAL if is_healthy else RED)

    if manquants:
        st.warning(f"Artefacts manquants : {', '.join(manquants)}")

    st.write("")
    st.markdown(f"""
    <div class="hq-card">
        <h5 style="margin-top:0;">Principe</h5>
        <p>Automatiser la surveillance financière en connectant l'ERP (Odoo) à un
        pipeline de traitement de données (ETL) qui alimente des modèles d'IA,
        le tout exposé via une API consultable en temps réel.</p>
        <p style="margin-bottom:0;">
            <span style='color:{AMBER};'>●</span> <strong>Détection statistique</strong> (Isolation Forest, XGBoost) —
            transactions qui s'écartent des patterns habituels<br>
            <span style='color:{TEAL};'>●</span> <strong>Détection métier</strong> (règle explicite) —
            factures en retard de paiement
        </p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# Onglet 2 — Anomalies détectées (Kaggle)
# ------------------------------------------------------------
with tab_anomalies:
    st.caption(
        "Filtré par défaut sur les sources Kaggle : Isolation Forest ne détecte "
        "aucune anomalie statistique sur les données Odoo à ce stade."
    )

    col_source, col_conf, col_limit = st.columns(3)
    source = col_source.selectbox("Source", ["kaggle_creditcard", "kaggle_ieee"])
    min_confidence = col_conf.slider("Confiance minimale", 0.0, 1.0, 0.5, 0.05)
    limit = col_limit.number_input("Résultats max", min_value=5, max_value=200, value=50)

    anomalies = api_get("/anomalies", params={
        "source": source, "min_confidence": min_confidence, "limit": limit,
    })

    if anomalies is None:
        pass  # l'erreur est déjà affichée par api_get
    elif not anomalies:
        st.info("Aucune anomalie ne correspond à ces filtres.")
    else:
        df = pd.DataFrame(anomalies)
        stat_block("ANOMALIES AFFICHÉES", str(len(df)), AMBER)
        st.write("")

        fig = go.Figure(go.Histogram(
            x=df["confidence_score"], nbinsx=20, marker_color=AMBER,
        ))
        fig.update_layout(title="Répartition des scores de confiance", height=320)
        st.plotly_chart(themed_chart(fig), use_container_width=True)

        st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# Onglet 3 — Factures Odoo en retard
# ------------------------------------------------------------
with tab_overdue:
    st.caption("Détection par règle métier : comparaison entre due_date et la date du jour.")

    min_days = st.slider("Retard minimum (jours)", 0, 400, 0, 10)
    overdue = api_get("/overdue", params={"min_days": min_days})

    if overdue is None:
        pass  # l'erreur est déjà affichée par api_get
    elif not overdue:
        st.success("Aucune facture en retard pour ce filtre.")
    else:
        df = pd.DataFrame(overdue)

        c1, c2, c3 = st.columns(3)
        with c1:
            stat_block("FACTURES EN RETARD", str(len(df)), AMBER)
        with c2:
            stat_block("RETARD LE PLUS CRITIQUE", f"{df['days_overdue'].max()}j", RED)
        with c3:
            stat_block("MONTANT CONCERNÉ", f"{df['amount'].sum():,.0f} €", MUTED)

        st.write("")
        df_sorted = df.sort_values("days_overdue", ascending=True)
        fig = go.Figure(go.Bar(
            x=df_sorted["days_overdue"], y=df_sorted["transaction_id"].astype(str),
            orientation="h",
            marker_color=[RED if d >= 200 else AMBER for d in df_sorted["days_overdue"]],
        ))
        fig.update_layout(title="Jours de retard par facture", height=max(320, len(df) * 28))
        st.plotly_chart(themed_chart(fig), use_container_width=True)

        st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# Onglet 4 — Tester une transaction
# ------------------------------------------------------------
with tab_predict:
    st.caption("Score une transaction avec les deux modèles et explique la décision XGBoost (SHAP).")

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        amount = c1.number_input("Montant (€)", min_value=0.0, value=85.0, step=10.0)
        amount_zscore = c2.number_input(
            "Écart au montant habituel (z-score)", value=0.3, step=0.1,
            help="0 = dans la moyenne. Plus la valeur est élevée, plus le montant est inhabituel.",
        )
        c3, c4 = st.columns(2)
        hour_of_day = c3.slider("Heure de la transaction", 0, 23, 14)
        day_of_week = c4.selectbox(
            "Jour de la semaine",
            options=list(range(7)),
            format_func=lambda i: ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"][i],
        )
        is_weekend = day_of_week >= 5

        submitted = st.form_submit_button("Tester", use_container_width=True)

    if submitted:
        result = api_post("/predict/both", {
            "amount": amount,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "amount_zscore": amount_zscore,
        })

    if submitted and result is not None:
        st.write("")
        st.markdown(f'<div class="hq-card">Consensus — {result["consensus"]}</div>', unsafe_allow_html=True)
        st.write("")

        col_if, col_xgb = st.columns(2)
        if_res = result["isolation_forest"]
        xgb_res = result["xgboost"]

        with col_if:
            st.markdown("##### Isolation Forest")
            st.caption("Non supervisé — applicable aux données Odoo")
            stat_block("ANOMALIE DÉTECTÉE", "Oui" if if_res["is_anomaly"] else "Non", AMBER if if_res["is_anomaly"] else TEAL)
            st.write("")
            stat_block("SCORE DE CONFIANCE", f"{if_res['confidence_score']:.1%}", MUTED)
            st.caption(if_res["interpretation"])

        with col_xgb:
            st.markdown("##### XGBoost")
            st.caption("Supervisé — nécessite des labels (non applicable à Odoo)")
            stat_block("FRAUDE DÉTECTÉE", "Oui" if xgb_res["is_fraud"] else "Non", AMBER if xgb_res["is_fraud"] else TEAL)
            st.write("")
            stat_block("PROBABILITÉ DE FRAUDE", f"{xgb_res['fraud_probability']:.1%}", MUTED)
            st.caption(xgb_res["interpretation"])

        shap_explanation = xgb_res.get("shap_explanation")
        if shap_explanation:
            st.write("")
            st.markdown("##### Pourquoi cette décision ? (explicabilité SHAP)")
            st.caption(shap_explanation["summary"])

            shap_df = pd.DataFrame(shap_explanation["top_features"]).sort_values("contribution")
            colors = [AMBER if d == "augmente le risque" else TEAL for d in shap_df["direction"]]
            fig = go.Figure(go.Bar(
                x=shap_df["contribution"], y=shap_df["label"],
                orientation="h", marker_color=colors,
            ))
            fig.update_layout(title="Contribution de chaque variable", height=280)
            st.plotly_chart(themed_chart(fig), use_container_width=True)

# ------------------------------------------------------------
# Onglet 5 — Expérimentation : entraînement natif sur Odoo
# ------------------------------------------------------------
with tab_experiment:
    st.markdown("""
    <div class="hq-card" style="border-left: 3px solid #E8A33D;">
        <strong>Expérimentation, pas une fonctionnalité de production.</strong><br>
        Le modèle utilisé partout ailleurs dans ce dashboard (onglets Anomalies, Tester une
        transaction) reste entraîné sur Kaggle Credit Card. Ici, un modèle jetable est entraîné
        à la demande directement sur les factures Odoo, pour objectiver une question précise :
        avec le volume de données actuel, qu'est-ce qu'un modèle natif détecte réellement ?
    </div>
    """, unsafe_allow_html=True)
    st.write("")

    if st.button("Lancer l'expérimentation", use_container_width=True):
        with st.spinner("Entraînement en cours sur les factures Odoo..."):
            experiment = api_get("/experiment/odoo-native")

        if experiment:
            st.caption(experiment["disclaimer"])
            st.write("")

            for result in experiment["results"]:
                st.markdown(f"##### Réglage : {result['label']} (contamination={result['contamination']})")
                c1, c2 = st.columns(2)
                with c1:
                    stat_block("FACTURES ANALYSÉES", str(result["n_invoices"]), MUTED)
                with c2:
                    stat_block("FACTURES SIGNALÉES", str(result["n_flagged"]), AMBER if result["n_flagged"] else TEAL)

                if result["flagged"]:
                    df_flagged = pd.DataFrame(result["flagged"])
                    df_flagged["jour"] = df_flagged["day_of_week"].map({
                        0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi",
                        4: "Vendredi", 5: "Samedi", 6: "Dimanche",
                    })
                    n_weekend = df_flagged["is_weekend"].sum()
                    if n_weekend > 0:
                        st.info(
                            f"{n_weekend} des {len(df_flagged)} factures signalées tombent un week-end — "
                            "cohérent avec l'administratif traité en dehors des heures de bureau chez Symphonia."
                        )
                    st.dataframe(
                        df_flagged[["raw_id", "amount", "jour", "payment_state", "days_overdue", "anomaly_score"]],
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.success("Aucune facture signalée avec ce réglage.")
                st.write("")