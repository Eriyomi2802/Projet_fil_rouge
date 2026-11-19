"""
dashboard.py
=============
Dashboard Streamlit — restitution visuelle du système de détection
d'anomalies financières.

Direction visuelle : alignée sur l'identité du PPT de soutenance — fond
clair, navy/or Symphonia, logo réel. Consomme exclusivement l'API
(jamais la base de données directement), conformément au rôle qui lui
est assigné dans le schéma d'architecture.

Usage :
    streamlit run scripts/dashboard.py

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""
import base64
import os
from datetime import datetime
from zoneinfo import ZoneInfo

PARIS_TZ = ZoneInfo("Europe/Paris")

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(
    page_title="Symphonia — Détection de fraude",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Palette & typographie — alignées sur le PPT de soutenance
# ============================================================
BG = "#FFFFFF"
SURFACE = "#F7F6F2"
BORDER = "#D8D8E0"
NAVY = "#1A1947"
MUTED = "#5A5A5A"
GOLD = "#C9A84C"
TEAL = "#2EA89A"
RED = "#D94F4F"

CHART_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=BG,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", color=NAVY, size=13),
        colorway=[GOLD, TEAL, MUTED],
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        margin=dict(l=10, r=10, t=40, b=10),
    )
)

# Logo Symphonia (le même fichier que le PPT), encodé en ligne
_LOGO_PATH_CANDIDATES = ["assets/symphonia_logo.jpeg", "scripts/assets/symphonia_logo.jpeg"]
_logo_b64 = None
for _p in _LOGO_PATH_CANDIDATES:
    if os.path.exists(_p):
        with open(_p, "rb") as _f:
            _logo_b64 = base64.b64encode(_f.read()).decode()
        break

# ============================================================
# CSS
# ============================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {NAVY};
}}

h1, h2, h3, h4, h5 {{
    font-family: 'EB Garamond', serif !important;
    font-weight: 600 !important;
    color: {NAVY} !important;
}}

p, span, label, [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {{
    color: {NAVY};
}}
[data-testid="stCaptionContainer"] {{
    color: {MUTED} !important;
}}
[data-testid="stAlert"] {{
    color: {NAVY} !important;
}}
[data-testid="stAlert"] p {{
    color: {NAVY} !important;
}}

[data-testid="stAppViewContainer"] {{
    background-color: {BG};
}}
[data-testid="stHeader"] {{
    background-color: transparent;
}}

[data-testid="stSidebar"] {{
    background-color: {SURFACE};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{
    color: {NAVY};
}}

.hq-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 2px solid {GOLD};
    padding-bottom: 14px;
    margin-bottom: 24px;
}}
.hq-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.hq-brand img {{ height: 34px; }}
.hq-brand-text {{
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: {NAVY};
    letter-spacing: 0.03em;
}}
.hq-brand-text b {{ color: {GOLD}; }}
.hq-status {{
    font-family: 'Inter', sans-serif;
    font-size: 12.5px;
    font-weight: 600;
    color: {TEAL};
}}
.hq-status.hq-down {{ color: {RED}; }}
.hq-dot {{
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    background: currentColor;
    margin-right: 6px;
}}
.hq-time {{
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    color: {MUTED};
}}
.hq-title {{
    font-family: 'EB Garamond', serif;
    font-size: 30px;
    font-weight: 600;
    color: {NAVY};
    margin: 4px 0 2px 0;
}}
.hq-subtitle {{
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    color: {MUTED};
}}

.hq-stat {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid var(--tone, {GOLD});
    border-radius: 4px;
    padding: 14px 16px;
}}
.hq-stat .hq-stat-value {{
    font-family: 'Inter', sans-serif;
    font-size: 26px;
    font-weight: 700;
    color: {NAVY};
    line-height: 1.1;
}}
.hq-stat .hq-stat-label {{
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    color: {MUTED};
    margin-top: 4px;
}}

.hq-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 18px 20px;
}}
.hq-card h5 {{ margin-top: 0; color: {NAVY}; }}

.hq-error {{
    background: {SURFACE};
    border: 1px solid #E8C4C4;
    border-left: 3px solid {RED};
    border-radius: 4px;
    padding: 14px 16px;
    font-family: 'Inter', sans-serif;
    color: {NAVY};
}}
.hq-error .hq-error-title {{ color: {RED}; font-weight: 600; margin-bottom: 4px; }}

.stTabs [data-baseweb="tab-list"] {{
    gap: 26px;
    border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    font-size: 14px;
    color: {MUTED};
    background-color: transparent;
    padding: 0 0 10px 0;
}}
.stTabs [aria-selected="true"] {{
    color: {NAVY} !important;
    border-bottom: 2px solid {GOLD} !important;
}}

.stButton button {{
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    background-color: {GOLD};
    color: {BG};
    border: none;
    border-radius: 4px;
}}
.stButton button:hover {{
    background-color: #D9BC6E;
    color: {BG};
}}

[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {{
    background-color: {BG};
    border: 1px solid {BORDER};
    color: {NAVY};
}}

hr {{ border-color: {BORDER}; }}
</style>
""", unsafe_allow_html=True)


def stat_block(label: str, value: str, tone: str = MUTED):
    st.markdown(f"""
    <div class="hq-stat" style="--tone: {tone};">
        <div class="hq-stat-value">{value}</div>
        <div class="hq-stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def themed_chart(fig: go.Figure) -> go.Figure:
    fig.update_layout(template=CHART_TEMPLATE)
    return fig


def show_api_error(title: str, detail: str):
    st.markdown(f"""
    <div class="hq-error">
        <div class="hq-error-title">{title}</div>
        <div>{detail}</div>
    </div>
    """, unsafe_allow_html=True)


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


with st.sidebar:
    if _logo_b64:
        st.markdown(f"""
        <div style="text-align:center; margin-bottom:8px;">
            <img src="data:image/jpeg;base64,{_logo_b64}" style="height:44px;">
        </div>
        """, unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:'EB Garamond',serif; font-size:19px; font-weight:600; text-align:center; color:{NAVY};">
        Symphonia
    </div>
    <div style="font-family:'Inter',sans-serif; font-size:12px; color:{MUTED}; text-align:center; margin-bottom:20px;">
        Détection de fraude & d'anomalies
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.token is None:
        username = st.text_input("Utilisateur")
        password = st.text_input("Mot de passe", type="password")
        if st.button("Se connecter", use_container_width=True):
            if login(username, password):
                st.rerun()
    else:
        st.markdown(f'<span style="color:{TEAL}; font-family:Inter, sans-serif; font-size:12.5px; font-weight:600;">● session active</span>', unsafe_allow_html=True)
        st.write("")
        if st.button("Se déconnecter", use_container_width=True):
            st.session_state.token = None
            st.rerun()

if st.session_state.token is None:
    st.markdown("""
    <div class="hq-title">Détection de fraude et d'anomalies financières</div>
    <div class="hq-subtitle">Connecte-toi dans la barre latérale pour accéder au tableau de bord.</div>
    """, unsafe_allow_html=True)
    st.stop()

# ============================================================
# En-tête
# ============================================================
try:
    health = api_get("/health")
    is_healthy = bool(health) and health.get("status") == "healthy"
except Exception:
    is_healthy = False
    health = {}

status_class = "" if is_healthy else "hq-down"
status_text = "SYSTÈME OPÉRATIONNEL" if is_healthy else "SYSTÈME INDISPONIBLE"

logo_html = f'<img src="data:image/jpeg;base64,{_logo_b64}">' if _logo_b64 else ""
st.markdown(f"""
<div class="hq-header">
    <div class="hq-brand">
        {logo_html}
        <div class="hq-brand-text">SYMPHONIA <b>CONSULTING</b></div>
    </div>
    <div style="text-align:right;">
        <span class="hq-status {status_class}"><span class="hq-dot"></span>{status_text}</span>
        <div class="hq-time">{datetime.now(PARIS_TZ).strftime('%d/%m/%Y · %H:%M')}</div>
    </div>
</div>
<div class="hq-title">Détection de fraude et d'anomalies financières</div>
<div class="hq-subtitle">Application au contexte du cabinet de conseil IT Symphonia</div>
<div style="height:18px;"></div>
""", unsafe_allow_html=True)

tab_overview, tab_anomalies, tab_overdue, tab_predict, tab_experiment, tab_history = st.tabs(
    ["📊 Vue d'ensemble", "🔍 Anomalies détectées", "🧾 Factures en retard", "⚡ Tester une transaction",
     "🧠 Expérimentation", "🕒 Historique"]
)

# ------------------------------------------------------------
# Onglet 1 — Vue d'ensemble
# ------------------------------------------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_block("MODÈLES CHARGÉS", str(len(health.get("models_loaded", []))), TEAL)
    manquants = health.get("models_missing", [])
    with c2:
        stat_block("ARTEFACTS MANQUANTS", str(len(manquants)), GOLD if manquants else TEAL)

    anomalies_creditcard = api_get("/anomalies", params={"source": "kaggle_creditcard", "limit": 500})
    anomalies_ieee = api_get("/anomalies", params={"source": "kaggle_ieee", "limit": 500})
    overdue_overview = api_get("/overdue")

    with c3:
        stat_block("ANOMALIES (Credit Card)", str(len(anomalies_creditcard)) if anomalies_creditcard is not None else "—", GOLD)
    with c4:
        stat_block("FACTURES EN RETARD", str(len(overdue_overview)) if overdue_overview is not None else "—",
                    GOLD if overdue_overview else TEAL)

    if manquants:
        st.warning(f"Artefacts manquants : {', '.join(manquants)}")

    st.write("")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### Répartition des anomalies par source")
        anomalies_all = []
        if anomalies_creditcard:
            anomalies_all.extend([{"source": "kaggle_creditcard", **r} for r in anomalies_creditcard])
        if anomalies_ieee:
            anomalies_all.extend([{"source": "kaggle_ieee", **r} for r in anomalies_ieee])
        if anomalies_all:
            df_src = pd.DataFrame(anomalies_all)
            counts = df_src["source"].value_counts()
            fig = go.Figure(go.Bar(
                x=counts.index, y=counts.values, marker_color=[GOLD, TEAL][:len(counts)],
            ))
            fig.update_layout(height=280)
            st.plotly_chart(themed_chart(fig), use_container_width=True)
        else:
            st.info("Aucune anomalie à afficher pour le moment.")

    with col_right:
        st.markdown("##### Principe")
        st.markdown(f"""
        <div class="hq-card">
            <p>Automatiser la surveillance financière en connectant l'ERP (Odoo) à un
            pipeline de traitement de données (ETL) qui alimente des modèles d'IA,
            le tout exposé via une API consultable en temps réel.</p>
            <p style="margin-bottom:0;">
                <span style='color:{GOLD};'>●</span> <strong>Détection statistique</strong> —
                transactions qui s'écartent des patterns habituels<br>
                <span style='color:{TEAL};'>●</span> <strong>Détection métier</strong> —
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
    source = col_source.selectbox("Source", ["kaggle_creditcard", "kaggle_ieee", "odoo"])
    min_confidence = col_conf.slider("Confiance minimale", 0.0, 1.0, 0.5, 0.05)
    limit = col_limit.number_input("Nombre de résultats max", min_value=5, max_value=200, value=50)

    anomalies = api_get("/anomalies", params={
        "source": source, "min_confidence": min_confidence, "limit": limit,
    })

    if anomalies is None:
        pass
    elif not anomalies:
        st.info("Aucune anomalie ne correspond à ces filtres.")
    else:
        df = pd.DataFrame(anomalies)
        stat_block("ANOMALIES AFFICHÉES", str(len(df)), GOLD)
        st.write("")

        fig = go.Figure(go.Scatter(
            x=df["amount"], y=df["confidence_score"], mode="markers",
            marker=dict(size=9, color=df["confidence_score"], colorscale=[[0, TEAL], [1, GOLD]], showscale=True,
                        line=dict(width=1, color=BORDER)),
            text=df["transaction_id"],
            hovertemplate="Transaction #%{text}<br>Montant : %{x:.2f}€<br>Confiance : %{y:.2f}<extra></extra>",
        ))
        fig.update_layout(
            title="Montant vs score de confiance",
            xaxis_title="Montant (€)", yaxis_title="Score de confiance",
            height=380,
        )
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
        pass
    elif not overdue:
        st.success("Aucune facture en retard pour ce filtre.")
    else:
        df = pd.DataFrame(overdue)

        col1, col2, col3 = st.columns(3)
        with col1:
            stat_block("FACTURES EN RETARD", str(len(df)), GOLD)
        with col2:
            stat_block("RETARD LE PLUS CRITIQUE", f"{df['days_overdue'].max()} jours", RED)
        with col3:
            total = f"{df['amount'].sum():,.0f}".replace(",", "\u00a0")
            stat_block("MONTANT TOTAL CONCERNÉ", f"{total}\u00a0€", MUTED)

        st.write("")
        df_sorted = df.sort_values("days_overdue", ascending=True)
        fig = go.Figure(go.Bar(
            x=df_sorted["days_overdue"],
            y="Facture " + df_sorted["transaction_id"].astype(str),
            orientation="h",
            marker=dict(color=[RED if d >= 200 else GOLD for d in df_sorted["days_overdue"]]),
        ))
        fig.update_layout(
            title="Jours de retard par facture",
            xaxis_title="Jours de retard", yaxis_title="Facture",
            height=400,
        )
        fig.update_yaxes(type="category")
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
            stat_block("ANOMALIE DÉTECTÉE", "Oui" if if_res["is_anomaly"] else "Non", GOLD if if_res["is_anomaly"] else TEAL)
            st.write("")
            stat_block("SCORE DE CONFIANCE", f"{if_res['confidence_score']:.1%}", MUTED)
            st.caption(if_res["interpretation"])

        with col_xgb:
            st.markdown("##### XGBoost")
            st.caption("Supervisé — nécessite des labels (non applicable à Odoo)")
            stat_block("FRAUDE DÉTECTÉE", "Oui" if xgb_res["is_fraud"] else "Non", GOLD if xgb_res["is_fraud"] else TEAL)
            st.write("")
            stat_block("PROBABILITÉ DE FRAUDE", f"{xgb_res['fraud_probability']:.1%}", MUTED)
            st.caption(xgb_res["interpretation"])

        shap_explanation = xgb_res.get("shap_explanation")
        if shap_explanation:
            st.write("")
            st.markdown("##### Pourquoi cette décision ? (explicabilité SHAP)")
            st.caption(shap_explanation["summary"])

            shap_df = pd.DataFrame(shap_explanation["top_features"]).sort_values("contribution")
            colors = [GOLD if d == "augmente le risque" else TEAL for d in shap_df["direction"]]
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
    st.markdown(f"""
    <div class="hq-card" style="border-left: 3px solid {GOLD};">
        Le modèle de production (Isolation Forest, entraîné sur Kaggle Credit Card) a été appliqué
        aux données Odoo : aucune anomalie détectée. Cette expérimentation teste l'alternative
        directe : entraîner nativement sur les données Symphonia elles-mêmes, avec les mêmes
        variables (montant, heure, jour, week-end, écart au montant habituel).<br><br>
        Un modèle définit "normal" à partir des données sur lesquelles il est entraîné. Le modèle
        de production s'appuie sur Kaggle, celui-ci s'appuie sur Odoo lui-même, d'où des résultats
        différents.<br><br>
        Résultat expérimental, distinct du modèle utilisé dans les autres onglets.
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
                    stat_block("FACTURES SIGNALÉES", str(result["n_flagged"]), GOLD if result["n_flagged"] else TEAL)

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

# ------------------------------------------------------------
# Onglet 6 — Historique
# ------------------------------------------------------------
with tab_history:
    st.caption(
        "Journal des synchronisations automatiques et évolution du nombre de factures en retard, "
        "jour après jour."
    )

    st.markdown("##### Évolution des factures en retard")
    overdue_history = api_get("/overdue-history")

    if overdue_history is None:
        pass
    elif len(overdue_history) < 2:
        st.info(
            "Pas encore assez de points pour tracer une évolution. Un instantané est enregistré "
            "automatiquement chaque nuit après la synchronisation Odoo — l'historique se construit "
            "à partir de maintenant, il n'y a pas de reconstruction rétroactive des jours passés."
        )
        if overdue_history:
            df_snap = pd.DataFrame(overdue_history)
            st.dataframe(df_snap, use_container_width=True, hide_index=True)
    else:
        df_hist = pd.DataFrame(overdue_history)
        fig = go.Figure(go.Scatter(
            x=df_hist["date"], y=df_hist["n_overdue"], mode="lines+markers",
            line=dict(color=GOLD, width=2), marker=dict(size=7),
        ))
        fig.update_layout(title="Nombre de factures en retard, par jour", height=320,
                           xaxis_title="Date", yaxis_title="Factures en retard")
        st.plotly_chart(themed_chart(fig), use_container_width=True)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

    st.write("")
    st.markdown("##### Journal des synchronisations automatiques")
    sync_history = api_get("/sync-history")

    if sync_history is None:
        pass
    elif not sync_history:
        st.info("Aucune synchronisation enregistrée pour le moment.")
    else:
        df_sync = pd.DataFrame(sync_history)
        status_labels = {"succes": "✅ Succès", "echec_collecte": "❌ Échec collecte", "echec_etl": "⚠️ Échec ETL"}
        df_sync["statut"] = df_sync["status"].map(status_labels).fillna(df_sync["status"])
        st.dataframe(
            df_sync[["created_at", "statut", "detail", "duration_seconds"]].rename(columns={
                "created_at": "Horodatage", "detail": "Détail", "duration_seconds": "Durée (s)"
            }),
            use_container_width=True, hide_index=True,
        )