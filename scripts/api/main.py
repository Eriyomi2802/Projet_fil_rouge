"""
main.py
========
API FastAPI — Détection de fraudes et d'anomalies financières.

Endpoints disponibles :
    GET  /                          : message de bienvenue (public)
    GET  /health                    : vérification que l'API et les modèles sont opérationnels (public)
    POST /token                     : authentification, retourne un JWT (public)
    POST /predict/isolation-forest  : score une transaction avec Isolation Forest (protégé)
    POST /predict/both              : score avec les deux modèles, IF + XGBoost + explicabilité SHAP (protégé)
    GET  /anomalies                 : liste des anomalies détectées en base (protégé)
    GET  /overdue                   : liste des factures Odoo en retard de paiement (protégé)

Authentification :
    Récupérer un token via POST /token (username + password, form-data),
    puis l'envoyer dans l'en-tête Authorization: Bearer <token> pour les
    endpoints protégés. Le token expire au bout de JWT_EXPIRATION_MINUTES
    (60 minutes par défaut).

    Simplification assumée pour ce projet académique : un seul compte de
    service partagé (API_USERNAME / API_PASSWORD dans .env), pas de base
    d'utilisateurs individuels. Le moindre privilège est appliqué côté base
    de données : l'API n'utilise que le rôle PostgreSQL en lecture seule
    (api_reader). Chaque requête est journalisée dans MongoDB (collection
    api_requests), sans son contenu.

Usage :
    uvicorn scripts.api.main:app --host 0.0.0.0 --port 8000 --reload

Hélène Cakposse — MSc Data Engineering ECE Paris 2026
"""

from functools import lru_cache
import os
import time
import asyncio
import joblib
import numpy as np
import shap
from datetime import datetime, timedelta
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

# ============================================================
# Configuration
# ============================================================
# L'API se connecte avec le rôle PostgreSQL en LECTURE SEULE (api_reader,
# défini dans scripts/init_db.sql), jamais avec le propriétaire de la base :
# principe du moindre privilège. Les écritures restent réservées à l'ETL.
POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_API_USER', 'api_reader')}:"
    f"{os.getenv('POSTGRES_API_PASSWORD', 'api_reader_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

MONGO_URL = (
    f"mongodb://{os.getenv('MONGO_USER', 'filrouge')}:"
    f"{os.getenv('MONGO_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('MONGO_HOST', 'localhost')}:"
    f"{os.getenv('MONGO_PORT', '27017')}/"
)

MODEL_IF_PATH   = "models/isolation_forest_common_v1.joblib"
SCALER_IF_PATH  = "models/scaler_common_v1.joblib"
MODEL_XGB_PATH  = "models/xgboost_common_v1.joblib"
SCALER_XGB_PATH = "models/scaler_xgboost_common_v1.joblib"

COMMON_FEATURES = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]

# Libellés lisibles pour les features, utilisés dans l'explication SHAP
FEATURE_LABELS_FR = {
    "amount": "le montant",
    "hour_of_day": "l'heure de la transaction",
    "day_of_week": "le jour de la semaine",
    "is_weekend": "le fait que ce soit un week-end",
    "amount_zscore": "l'écart au montant habituel",
}

# ------------------------------------------------------------
# Authentification JWT
# ------------------------------------------------------------
# ATTENTION : SECRET_KEY a une valeur par défaut ci-dessous UNIQUEMENT
# pour que l'API démarre sans configuration en développement local. Cette
# valeur par défaut ne doit JAMAIS être utilisée telle quelle : définir un
# vrai secret (ex. `openssl rand -hex 32`) dans .env avant tout déploiement,
# même en démo.
SECRET_KEY = os.getenv("SECRET_KEY", "changez-moi-avant-tout-usage-reel")  # voir validate_security_config
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_MINUTES = int(os.getenv("JWT_EXPIRATION_MINUTES", "60"))

API_USERNAME = os.getenv("API_USERNAME", "symphonia")
API_PASSWORD = os.getenv("API_PASSWORD", "changez-moi")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Environnement d'exécution : "development" (défaut) ou "production".
API_ENV = os.getenv("API_ENV", "development").lower()
DEFAULT_SECRET_KEY = "changez-moi-avant-tout-usage-reel"
DEFAULT_API_PASSWORD = "changez-moi"

# Origines autorisées pour les appels navigateur (CORS), séparées par des virgules.
CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()
]


def validate_security_config(env: str, secret_key: str, api_password: str) -> None:
    """Refuse de démarrer en production avec des secrets par défaut."""
    if env != "production":
        return
    problems = []
    if secret_key == DEFAULT_SECRET_KEY:
        problems.append("SECRET_KEY a encore sa valeur par défaut")
    if api_password == DEFAULT_API_PASSWORD:
        problems.append("API_PASSWORD a encore sa valeur par défaut")
    if problems:
        raise RuntimeError(
            "Configuration non sécurisée en production : " + " ; ".join(problems)
            + ". Définir ces variables dans .env (ex. `openssl rand -hex 32`)."
        )


validate_security_config(API_ENV, SECRET_KEY, API_PASSWORD)

# ============================================================
# Initialisation de l'application
# ============================================================
app = FastAPI(
    title="Anomaly Detection API",
    description=(
        "API pour la détection d'anomalies financières. "
        "Projet Fil Rouge — MSc Data Engineering ECE Paris 2026. "
        "Auteure : Hélène Cakposse."
    ),
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# ------------------------------------------------------------
# Journalisation des requêtes (traçabilité : LCEN, MiFID II)
# ------------------------------------------------------------
# On enregistre QUI appelle QUOI et avec quel résultat, jamais le contenu
# des requêtes ni des réponses (minimisation des données, RGPD).
# L'écriture se fait en arrière-plan : elle n'ajoute aucune latence à la
# réponse, et une panne de MongoDB ne fait jamais échouer l'API.
_mongo_state = {"client": None, "down_until": 0.0}
LOG_RETENTION_DAYS = int(os.getenv("LOG_RETENTION_DAYS", "365"))


def _write_request_log(entry: dict) -> None:
    now = time.time()
    if now < _mongo_state["down_until"]:
        return
    try:
        if _mongo_state["client"] is None:
            from pymongo import MongoClient
            url = (
                f"mongodb://{os.getenv('MONGO_USER', 'filrouge')}:"
                f"{os.getenv('MONGO_PASSWORD', 'filrouge_pwd')}@"
                f"{os.getenv('MONGO_HOST', 'localhost')}:"
                f"{os.getenv('MONGO_PORT', '27017')}/"
            )
            client = MongoClient(url, serverSelectionTimeoutMS=500)
            # Conservation limitée : suppression automatique après LOG_RETENTION_DAYS
            # (365 jours par défaut, durée de conservation des journaux d'accès, LCEN).
            client["pipeline_logs"]["api_requests"].create_index(
                "created_at", expireAfterSeconds=LOG_RETENTION_DAYS * 86400
            )
            _mongo_state["client"] = client
        _mongo_state["client"]["pipeline_logs"]["api_requests"].insert_one(entry)
    except Exception:
        # MongoDB indisponible : on réessaiera dans 60 s, sans bloquer l'API.
        _mongo_state["client"] = None
        _mongo_state["down_until"] = now + 60


def _username_from_header(auth_header: Optional[str]) -> Optional[str]:
    if not auth_header or not auth_header.lower().startswith("bearer "):
        return None
    try:
        return jwt.decode(auth_header[7:], SECRET_KEY, algorithms=[JWT_ALGORITHM]).get("sub")
    except JWTError:
        return None


@app.middleware("http")
async def log_requests(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    entry = {
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": round((time.perf_counter() - start) * 1000, 2),
        "user": _username_from_header(request.headers.get("authorization")),
        "client_ip": request.client.host if request.client else None,
        "created_at": datetime.utcnow(),
    }
    asyncio.get_running_loop().run_in_executor(None, _write_request_log, entry)
    return response

# ============================================================
# Chargement des modèles au démarrage
# ============================================================
models = {}

@app.on_event("startup")
def load_models():
    """Charge les modèles au démarrage de l'API."""
    for key, path in [
        ("if_model",   MODEL_IF_PATH),
        ("if_scaler",  SCALER_IF_PATH),
        ("xgb_model",  MODEL_XGB_PATH),
        ("xgb_scaler", SCALER_XGB_PATH),
    ]:
        if os.path.exists(path):
            models[key] = joblib.load(path)
            print(f"Modèle chargé : {path}")
        else:
            print(f"ATTENTION : artefact introuvable : {path}")

    # Explainer SHAP pour XGBoost (explicabilité — exigence MiFID II citée
    # dans le Livrable Phase 1). TreeExplainer est rapide et exact pour les
    # modèles à base d'arbres, contrairement à KernelExplainer.
    if "xgb_model" in models:
        models["xgb_explainer"] = shap.TreeExplainer(models["xgb_model"])
        print("Explainer SHAP chargé pour XGBoost")


@lru_cache(maxsize=1)
def get_engine():
    """Moteur SQLAlchemy unique, avec pool de connexions réutilisées.
    Recréer un moteur à chaque requête rouvrait une connexion PostgreSQL
    à chaque appel, ce qui coûtait plusieurs dizaines de millisecondes."""
    return create_engine(POSTGRES_URL, pool_size=5, pool_pre_ping=True)


# ============================================================
# Schémas Pydantic
# ============================================================
class TransactionInput(BaseModel):
    amount: float = Field(..., description="Montant de la transaction en euros", example=1500.0)
    hour_of_day: int = Field(..., ge=0, le=23, description="Heure de la transaction (0-23)", example=14)
    day_of_week: int = Field(..., ge=0, le=6, description="Jour de la semaine (0=lundi, 6=dimanche)", example=2)
    is_weekend: bool = Field(..., description="True si la transaction a lieu le week-end", example=False)
    amount_zscore: Optional[float] = Field(None, description="Score Z du montant (0.0 par défaut si absent)", example=1.2)

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 1500.0,
                "hour_of_day": 14,
                "day_of_week": 2,
                "is_weekend": False,
                "amount_zscore": 1.2
            }
        }


class IsolationForestResult(BaseModel):
    is_anomaly: bool
    confidence_score: float
    interpretation: str
    model: str = "isolation_forest_common_v1"


class BothModelsResult(BaseModel):
    isolation_forest: IsolationForestResult
    xgboost: dict
    consensus: str


class AnomalyRecord(BaseModel):
    transaction_id: int
    source: str
    amount: float
    transaction_date: Optional[str]
    transaction_type: Optional[str]
    confidence_score: float
    detected_at: Optional[str]


class OverdueRecord(BaseModel):
    transaction_id: int
    amount: float
    transaction_date: Optional[str]
    transaction_type: Optional[str]
    sender_code: Optional[str]
    payment_state: Optional[str]
    due_date: Optional[str]
    days_overdue: Optional[int]


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


# ============================================================
# Utilitaires
# ============================================================
def prepare_features(data: TransactionInput) -> np.ndarray:
    """Prépare le vecteur de features à partir des données entrantes."""
    amount_zscore = data.amount_zscore if data.amount_zscore is not None else 0.0
    return np.array([[
        data.amount,
        data.hour_of_day,
        data.day_of_week,
        int(data.is_weekend),
        amount_zscore
    ]])


def interpret_score(score: float, is_anomaly: bool) -> str:
    """
    Interprète un score de confiance normalisé entre 0 et 1.

    is_anomaly est la décision binaire du modèle (predict() pour Isolation
    Forest, seuil 0.5 pour XGBoost). Le texte retourné est toujours cohérent
    avec cette décision : si le modèle a classé la transaction comme anomalie,
    l'interprétation ne peut jamais dire "Normal — aucune anomalie détectée",
    même si le score continu associé est faible.
    """
    if not is_anomaly:
        return "Normal — aucune anomalie détectée"
    if score >= 0.8:
        return "Très suspect — vérification manuelle fortement recommandée"
    elif score >= 0.6:
        return "Modérément suspect — à surveiller"
    elif score >= 0.4:
        return "Légèrement inhabituel — dans les limites acceptables"
    else:
        return "Anomalie détectée (signal faible) — écart mineur mais jugé significatif par le modèle"


def create_access_token(username: str) -> str:
    """Génère un JWT signé, valide pendant JWT_EXPIRATION_MINUTES."""
    expire = datetime.utcnow() + timedelta(minutes=JWT_EXPIRATION_MINUTES)
    payload = {"sub": username, "exp": expire}
    return jwt.encode(payload, SECRET_KEY, algorithm=JWT_ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    """
    Dépendance FastAPI qui valide le JWT présent dans l'en-tête
    Authorization: Bearer <token>. Lève une 401 si le token est absent,
    invalide, ou expiré.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Token invalide ou expiré",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[JWT_ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        return username
    except JWTError:
        raise credentials_exception


def explain_xgboost(X_scaled: np.ndarray) -> dict:
    """
    Calcule les valeurs SHAP pour une transaction, afin d'expliquer la
    prédiction XGBoost (exigence d'explicabilité citée dans le Livrable
    Phase 1, en lien avec MiFID II).

    SHAP décompose la prédiction du modèle en la contribution de chaque
    variable d'entrée : une valeur positive pousse vers "fraude", une
    valeur négative pousse vers "non-fraude". La somme des contributions,
    plus une valeur de base (expected_value), redonne la prédiction brute
    du modèle.
    """
    raw_shap = models["xgb_explainer"].shap_values(X_scaled)
    # Selon la version de shap et le type de modèle, shap_values() renvoie
    # soit un ndarray (n_samples, n_features), soit une liste [classe_0,
    # classe_1] — on gère les deux pour rester robuste aux mises à jour.
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[1]  # classe positive (fraude)
    values = raw_shap[0]  # une seule transaction

    contributions = [
        {
            "feature": feat,
            "label": FEATURE_LABELS_FR.get(feat, feat),
            "contribution": round(float(val), 4),
            "direction": "augmente le risque" if val > 0 else "diminue le risque",
        }
        for feat, val in zip(COMMON_FEATURES, values)
    ]
    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)

    top = contributions[0]
    summary = (
        f"Le facteur qui pèse le plus dans cette décision est {top['label']} "
        f"({top['direction']})."
    )

    return {"top_features": contributions[:3], "summary": summary}


# ============================================================
# Endpoints
# ============================================================
@app.get("/", tags=["Système"])
def read_root():
    return {"message": "API de détection d'anomalies financières"}


@app.get("/health", tags=["Système"])
def health_check():
    """Vérifie que l'API est opérationnelle et que les modèles sont chargés."""
    loaded = list(models.keys())
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": loaded,
        "models_missing": [
            k for k in ["if_model", "if_scaler", "xgb_model", "xgb_scaler"]
            if k not in loaded
        ]
    }


@app.post("/token", response_model=Token, tags=["Système"])
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Authentification : retourne un JWT valide pendant JWT_EXPIRATION_MINUTES.

    Compte de service unique défini dans .env (API_USERNAME / API_PASSWORD) —
    voir la note de simplification en en-tête de ce fichier.
    """
    if form_data.username != API_USERNAME or form_data.password != API_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiants incorrects",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(form_data.username)
    return Token(access_token=token, expires_in_minutes=JWT_EXPIRATION_MINUTES)


@app.post("/predict/isolation-forest", response_model=IsolationForestResult, tags=["Prédiction"])
def predict_isolation_forest(transaction: TransactionInput, current_user: str = Depends(get_current_user)):
    """
    Score une transaction avec Isolation Forest (modèle non supervisé).

    Retourne un score de confiance entre 0 et 1 :
    plus le score est élevé, plus la transaction est inhabituelle.
    """
    if "if_model" not in models or "if_scaler" not in models:
        raise HTTPException(
            status_code=503,
            detail="Modèle Isolation Forest non disponible. Vérifiez les artefacts dans models/."
        )

    X = prepare_features(transaction)
    X_scaled = models["if_scaler"].transform(X)

    raw_pred = models["if_model"].predict(X_scaled)[0]
    is_anomaly = raw_pred == -1

    raw_score = -models["if_model"].decision_function(X_scaled)[0]
    confidence = float(min(max(raw_score + 0.1, 0.0), 1.0))

    return IsolationForestResult(
        is_anomaly=bool(is_anomaly),
        confidence_score=round(confidence, 4),
        interpretation=interpret_score(confidence, is_anomaly),
        model="isolation_forest_common_v1"
    )


@app.post("/predict/both", response_model=BothModelsResult, tags=["Prédiction"])
def predict_both(transaction: TransactionInput, current_user: str = Depends(get_current_user)):
    """
    Score une transaction avec les deux modèles (Isolation Forest + XGBoost).

    Note : XGBoost a été entraîné sur des données labellisées (Credit Card Fraud).
    Isolation Forest est non supervisé et détecte les comportements inhabituels.
    La sortie XGBoost inclut une explication SHAP (quelles variables ont le
    plus pesé dans la décision), pour répondre à l'exigence d'explicabilité
    citée dans le Livrable Phase 1 (MiFID II).
    """
    if len(models) < 4:
        raise HTTPException(
            status_code=503,
            detail="Un ou plusieurs modèles ne sont pas disponibles. Vérifiez les artefacts dans models/."
        )

    X = prepare_features(transaction)

    # Isolation Forest
    X_if_scaled = models["if_scaler"].transform(X)
    raw_pred_if = models["if_model"].predict(X_if_scaled)[0]
    is_anomaly_if = raw_pred_if == -1
    raw_score_if = -models["if_model"].decision_function(X_if_scaled)[0]
    confidence_if = float(min(max(raw_score_if + 0.1, 0.0), 1.0))

    # XGBoost
    X_xgb_scaled = models["xgb_scaler"].transform(X)
    proba_xgb = float(models["xgb_model"].predict_proba(X_xgb_scaled)[0][1])
    pred_xgb = proba_xgb >= 0.5

    # Explicabilité SHAP (XGBoost uniquement — Isolation Forest n'a pas la
    # même exigence réglementaire citée dans le Livrable Phase 1)
    shap_explanation = None
    if "xgb_explainer" in models:
        try:
            shap_explanation = explain_xgboost(X_xgb_scaled)
        except Exception as e:
            print(f"ATTENTION : échec du calcul SHAP ({e}) — prédiction renvoyée sans explication")

    # Consensus
    if is_anomaly_if and pred_xgb:
        consensus = "Les deux modèles signalent cette transaction comme suspecte."
    elif is_anomaly_if:
        consensus = "Isolation Forest signale une anomalie. XGBoost ne détecte pas de fraude."
    elif pred_xgb:
        consensus = "XGBoost détecte une fraude potentielle. Isolation Forest ne signale pas d'anomalie."
    else:
        consensus = "Aucun des deux modèles ne signale d'anomalie."

    return BothModelsResult(
        isolation_forest=IsolationForestResult(
            is_anomaly=bool(is_anomaly_if),
            confidence_score=round(confidence_if, 4),
            interpretation=interpret_score(confidence_if, is_anomaly_if),
            model="isolation_forest_common_v1"
        ),
        xgboost={
            "is_fraud": bool(pred_xgb),
            "fraud_probability": round(proba_xgb, 4),
            "interpretation": interpret_score(proba_xgb, pred_xgb),
            "model": "xgboost_v1",
            "shap_explanation": shap_explanation
        },
        consensus=consensus
    )


@app.get("/anomalies", response_model=List[AnomalyRecord], tags=["Consultation"])
def get_anomalies(
    source: Optional[str] = None,
    limit: int = 50,
    min_confidence: float = 0.5,
    current_user: str = Depends(get_current_user)
):
    """
    Retourne la liste des transactions détectées comme anomalies en base.

    Paramètres :
        source          : filtre par source (kaggle_creditcard, kaggle_ieee, odoo)
        limit           : nombre maximum de résultats (défaut : 50)
        min_confidence  : score de confiance minimum (défaut : 0.5)
    """
    engine = get_engine()

    source_filter = "AND c.source = :source" if source else ""
    query = f"""
        SELECT
            p.transaction_id,
            c.source,
            c.amount,
            c.transaction_date::text,
            c.transaction_type,
            p.confidence as confidence_score,
            p.predicted_at::text as detected_at
        FROM predictions p
        JOIN clean_transactions c ON p.transaction_id = c.id
        WHERE p.prediction = TRUE
          AND p.confidence >= :min_confidence
          {source_filter}
        ORDER BY p.confidence DESC
        LIMIT :limit
    """

    params = {"min_confidence": min_confidence, "limit": limit}
    if source:
        params["source"] = source

    with engine.connect() as conn:
        result = conn.execute(text(query), params)
        rows = result.fetchall()

    return [
        AnomalyRecord(
            transaction_id=row.transaction_id,
            source=row.source,
            amount=float(row.amount),
            transaction_date=row.transaction_date,
            transaction_type=row.transaction_type,
            confidence_score=float(row.confidence_score),
            detected_at=row.detected_at
        )
        for row in rows
    ]


@app.get("/overdue", response_model=List[OverdueRecord], tags=["Consultation"])
def get_overdue_invoices(min_days: int = 0, current_user: str = Depends(get_current_user)):
    """
    Retourne la liste des factures Odoo en retard de paiement.

    Paramètres :
        min_days : nombre minimum de jours de retard (défaut : 0)
    """
    engine = get_engine()

    query = """
        SELECT
            c.id as transaction_id,
            c.amount,
            c.transaction_date::text,
            c.transaction_type,
            r.sender_code,
            c.payment_state,
            c.due_date::text,
            c.days_overdue
        FROM clean_transactions c
        JOIN raw_transactions r ON c.raw_id = r.id
        WHERE c.source = 'odoo'
          AND c.is_overdue = TRUE
          AND c.days_overdue >= :min_days
        ORDER BY c.days_overdue DESC
    """

    with engine.connect() as conn:
        result = conn.execute(text(query), {"min_days": min_days})
        rows = result.fetchall()

    return [
        OverdueRecord(
            transaction_id=row.transaction_id,
            amount=float(row.amount),
            transaction_date=row.transaction_date,
            transaction_type=row.transaction_type,
            sender_code=row.sender_code,
            payment_state=row.payment_state,
            due_date=row.due_date,
            days_overdue=row.days_overdue
        )
        for row in rows
    ]


# ============================================================
# EXPÉRIMENTATION — entraînement natif sur les données Odoo
# ============================================================
# Ceci N'EST PAS un endpoint de production : le modèle utilisé en
# production (isolation_forest_common_v1.joblib) reste entraîné sur
# Kaggle Credit Card. Cet endpoint entraîne un modèle JETABLE,
# directement sur les factures Odoo, pour objectiver l'hypothèse
# qu'avec trop peu de données (138 factures), un modèle natif
# mémorise plutôt qu'il n'apprend un vrai pattern statistique.
# Résultat documenté dans le rapport et la présentation comme une
# expérimentation, pas une fonctionnalité retenue pour un usage
# courant chez Symphonia (voir notes de présentateur).

class ExperimentFlaggedInvoice(BaseModel):
    raw_id: int
    amount: float
    hour_of_day: int
    day_of_week: int
    is_weekend: bool
    payment_state: Optional[str]
    days_overdue: Optional[int]
    anomaly_score: float


class ExperimentResult(BaseModel):
    contamination: float
    label: str
    n_invoices: int
    n_flagged: int
    flagged: List[ExperimentFlaggedInvoice]


class OdooNativeExperimentResponse(BaseModel):
    disclaimer: str
    n_invoices_total: int
    results: List[ExperimentResult]


@app.get("/experiment/odoo-native", response_model=OdooNativeExperimentResponse, tags=["Expérimentation"])
def experiment_odoo_native(current_user: str = Depends(get_current_user)):
    """
    EXPÉRIMENTATION — entraîne Isolation Forest directement sur les
    factures Odoo (pas sur Kaggle), à la demande, pour illustrer
    concrètement la condition n°1 des slides Résultats/Avancement :
    ce test ne remplace pas le modèle de production, il objective
    l'hypothèse du manque de volume de données.

    Modèle jetable : entraîné à chaque appel, jamais sauvegardé dans
    models/, jamais utilisé par /predict/*.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import pandas as pd

    engine = get_engine()
    query = f"""
        SELECT raw_id, {", ".join(COMMON_FEATURES)}, payment_state, days_overdue
        FROM clean_transactions
        WHERE source = 'odoo'
        ORDER BY raw_id
    """
    df = pd.read_sql(query, engine)
    if len(df) < 10:
        raise HTTPException(
            status_code=422,
            detail="Pas assez de factures Odoo pour un test significatif (minimum 10)."
        )

    df["is_weekend"] = df["is_weekend"].astype(int)
    X = df[COMMON_FEATURES].copy()

    settings = [
        (0.0017, "identique à la production"),
        (0.05, "exploratoire, 5%"),
    ]

    results = []
    for contamination, label in settings:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = IsolationForest(contamination=contamination, n_estimators=100, random_state=42)
        predictions = model.fit_predict(X_scaled)
        scores = -model.decision_function(X_scaled)

        df_result = df.copy()
        df_result["is_anomaly"] = predictions == -1
        df_result["anomaly_score"] = scores
        flagged_df = df_result[df_result["is_anomaly"]].sort_values("anomaly_score", ascending=False)

        flagged = [
            ExperimentFlaggedInvoice(
                raw_id=int(row.raw_id),
                amount=float(row.amount),
                hour_of_day=int(row.hour_of_day),
                day_of_week=int(row.day_of_week),
                is_weekend=bool(row.is_weekend),
                payment_state=row.payment_state,
                days_overdue=int(row.days_overdue) if row.days_overdue is not None else None,
                anomaly_score=round(float(row.anomaly_score), 4),
            )
            for row in flagged_df.itertuples()
        ]

        results.append(ExperimentResult(
            contamination=contamination,
            label=label,
            n_invoices=len(df),
            n_flagged=len(flagged),
            flagged=flagged,
        ))

    return OdooNativeExperimentResponse(
        disclaimer=(
            "Expérimentation, pas un résultat de production : ce modèle est "
            "entraîné à la volée sur les factures Odoo, jamais sauvegardé, et "
            "ne remplace pas isolation_forest_common_v1.joblib utilisé par "
            "/predict/*. Objectif : objectiver la condition de volume de données "
            "insuffisant pour un entraînement natif fiable."
        ),
        n_invoices_total=len(df),
        results=results,
    )


# ============================================================
# HISTORIQUE — journal de synchronisation et instantanés
# ============================================================
# Ces deux endpoints exposent des collections MongoDB déjà alimentées
# par le scheduler (pipeline_logs.odoo_sync_runs, pipeline_logs.overdue_snapshots)
# mais jamais consultables via l'API jusqu'ici.

class SyncRun(BaseModel):
    status: str
    detail: str
    duration_seconds: float
    created_at: str


class OverdueSnapshot(BaseModel):
    date: str
    n_overdue: int
    max_days_overdue: int
    total_amount: float


@app.get("/sync-history", response_model=List[SyncRun], tags=["Historique"])
def get_sync_history(limit: int = 20, current_user: str = Depends(get_current_user)):
    """Journal des synchronisations Odoo automatiques (scheduler), les plus récentes d'abord."""
    try:
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        db = client["pipeline_logs"]
        rows = list(db["odoo_sync_runs"].find().sort("created_at", -1).limit(limit))
        client.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MongoDB indisponible : {e}")

    return [
        SyncRun(
            status=row.get("status", "inconnu"),
            detail=row.get("detail", ""),
            duration_seconds=row.get("duration_seconds", 0.0),
            created_at=row["created_at"].isoformat() if row.get("created_at") else "",
        )
        for row in rows
    ]


@app.get("/overdue-history", response_model=List[OverdueSnapshot], tags=["Historique"])
def get_overdue_history(limit: int = 90, current_user: str = Depends(get_current_user)):
    """
    Instantanés quotidiens du nombre de factures en retard, du pire cas et
    du montant total concerné. Un point par jour depuis la mise en place
    de cet enregistrement — pas d'historique rétroactif avant cette date.
    """
    try:
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        db = client["pipeline_logs"]
        rows = list(db["overdue_snapshots"].find().sort("date", 1).limit(limit))
        client.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MongoDB indisponible : {e}")

    return [
        OverdueSnapshot(
            date=row["date"],
            n_overdue=row.get("n_overdue", 0),
            max_days_overdue=row.get("max_days_overdue", 0),
            total_amount=row.get("total_amount", 0.0),
        )
        for row in rows
    ]