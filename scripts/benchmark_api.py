"""
benchmark_api.py
=================
Mesure le temps de réponse de l'API (critère du cahier des charges :
réponse en moins de 500 ms) et enregistre le résultat dans un fichier JSON.

Usage (API démarrée) :
    python scripts/benchmark_api.py
    python scripts/benchmark_api.py --url http://localhost:8000 --n 100

Les identifiants sont lus dans .env (API_USERNAME, API_PASSWORD).

Hélène Cakposse, MSc Data Engineering ECE Paris 2026
"""
import os
import json
import time
import argparse
import statistics
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()

TRANSACTION = {
    "amount": 129.9, "hour_of_day": 14, "day_of_week": 2,
    "is_weekend": False, "amount_zscore": 0.4,
}
SEUIL_MS = 500


def percentile(values, p):
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(p / 100 * len(ordered) + 0.5)) - 1))
    return ordered[k]


def mesurer(session, method, url, n, **kwargs):
    durees = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = session.request(method, url, timeout=10, **kwargs)
        durees.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
    return durees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=50, help="requêtes par endpoint")
    ap.add_argument("--out", default="logs/benchmark_api.json")
    a = ap.parse_args()

    s = requests.Session()
    r = s.post(f"{a.url}/token", data={
        "username": os.getenv("API_USERNAME", "symphonia"),
        "password": os.getenv("API_PASSWORD", "changez-moi"),
    }, timeout=10)
    r.raise_for_status()
    s.headers["Authorization"] = f"Bearer {r.json()['access_token']}"

    cas = [
        ("GET", "/health", {}),
        ("POST", "/predict/isolation-forest", {"json": TRANSACTION}),
        ("POST", "/predict/both", {"json": TRANSACTION}),
        ("GET", "/anomalies?limit=50", {}),
        ("GET", "/overdue", {}),
    ]
    resultats = {}
    print(f"{'endpoint':32} {'p50':>8} {'p95':>8} {'max':>8}   (ms, n={a.n})")
    for method, path, kw in cas:
        mesurer(s, method, a.url + path, 3, **kw)          # échauffement
        d = mesurer(s, method, a.url + path, a.n, **kw)
        res = {"p50": round(statistics.median(d), 1), "p95": round(percentile(d, 95), 1), "max": round(max(d), 1)}
        resultats[f"{method} {path}"] = res
        ok = "OK " if res["p95"] < SEUIL_MS else "LENT"
        print(f"{method + ' ' + path:32} {res['p50']:8} {res['p95']:8} {res['max']:8}   {ok}")

    sortie = {"date": datetime.now().isoformat(timespec="seconds"), "n": a.n,
              "seuil_ms": SEUIL_MS, "resultats": resultats}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=2, ensure_ascii=False)
    print(f"Résultats enregistrés dans {a.out}")


if __name__ == "__main__":
    main()
