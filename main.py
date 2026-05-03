import gzip
import json
import os
import threading
from datetime import datetime
from typing import List, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# -----------------------------
# FILES (OFICIAIS)
# -----------------------------
DATASET_GZ = "resources/references.json.gz"
MCC_FILE = "resources/mcc_risk.json"
NORM_FILE = "resources/normalization.json"

VECTORS_FILE = "vectors.npy"
LABELS_FILE = "labels.npy"

K = 5
THRESHOLD = 0.6

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

X = None
y = None
X_NORM_SQ = None
MCC_RISK = {}
NORM = {}
IS_READY = False
STARTUP_ERROR = None
TLS = threading.local()


# -----------------------------
# MODELS
# -----------------------------
class Transaction(BaseModel):
    amount: float
    installments: int
    requested_at: str


class Customer(BaseModel):
    avg_amount: float
    tx_count_24h: int
    known_merchants: List[str]


class Merchant(BaseModel):
    id: str
    mcc: str
    avg_amount: float


class Terminal(BaseModel):
    is_online: bool
    card_present: bool
    km_from_home: float


class LastTransaction(BaseModel):
    timestamp: str
    km_from_current: float


class FraudRequest(BaseModel):
    id: str
    transaction: Transaction
    customer: Customer
    merchant: Merchant
    terminal: Terminal
    last_transaction: Optional[LastTransaction] = None


# -----------------------------
# HELPERS
# -----------------------------
def clamp(x):
    return max(0.0, min(1.0, x))


def parse_datetime(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def minutes_between(t1, t2):
    return abs((t1 - t2).total_seconds()) / 60.0


# -----------------------------
# LOAD CONFIG FILES
# -----------------------------
def load_configs():
    global MCC_RISK, NORM

    with open(MCC_FILE) as f:
        MCC_RISK = json.load(f)

    with open(NORM_FILE) as f:
        NORM = json.load(f)


# -----------------------------
# DATASET CONVERSION (.gz → npy)
# -----------------------------
def convert_dataset():
    print("Convertendo references.json.gz -> NumPy...")

    vectors = []
    labels = []

    with gzip.open(DATASET_GZ, "rt") as f:
        data = json.load(f)

        for item in data:
            vectors.append(item["vector"])
            labels.append(1 if item["label"] == "fraud" else 0)

    X_local = np.array(vectors, dtype=np.float32)
    y_local = np.array(labels, dtype=np.uint8)

    np.save(VECTORS_FILE, X_local)
    np.save(LABELS_FILE, y_local)

    print("Conversão finalizada.")


def load_data():
    global X, y, X_NORM_SQ

    if not os.path.exists(VECTORS_FILE):
        convert_dataset()

    X = np.load(VECTORS_FILE, mmap_mode="r")
    y = np.load(LABELS_FILE, mmap_mode="r")

    X_NORM_SQ = np.sum(X * X, axis=1, dtype=np.float32)

    print("Dataset carregado:", X.shape)


def warmup():
    # Force a linear read over precomputed norms to warm file-backed pages.
    _ = float(np.sum(X_NORM_SQ, dtype=np.float64))

    # Warm BLAS/Numpy path used by knn with a couple of synthetic queries.
    q0 = np.zeros(14, dtype=np.float32)
    q1 = np.ones(14, dtype=np.float32)
    knn(q0)
    knn(q1)


def get_distance_buffer():
    dists = getattr(TLS, "dists", None)
    size = X.shape[0]
    if dists is None or dists.shape[0] != size:
        dists = np.empty(size, dtype=np.float32)
        TLS.dists = dists
    return dists


# -----------------------------
# VECTORIZATION (14 DIM)
# -----------------------------
def vectorize(p: FraudRequest):
    tx = p.transaction
    c = p.customer
    m = p.merchant
    t = p.terminal
    last = p.last_transaction

    dt = parse_datetime(tx.requested_at)

    max_amount = NORM["max_amount"]
    max_installments = NORM["max_installments"]
    ratio = NORM["amount_vs_avg_ratio"]
    max_minutes = NORM["max_minutes"]
    max_km = NORM["max_km"]
    max_tx = NORM["max_tx_count_24h"]
    max_merch = NORM["max_merchant_avg_amount"]

    v0 = clamp(tx.amount / max_amount)
    v1 = clamp(tx.installments / max_installments)
    v2 = clamp((tx.amount / c.avg_amount) / ratio)
    v3 = dt.hour / 23.0
    v4 = dt.weekday() / 6.0

    if last is None:
        v5 = -1.0
        v6 = -1.0
    else:
        last_dt = parse_datetime(last.timestamp)
        v5 = clamp(minutes_between(dt, last_dt) / max_minutes)
        v6 = clamp(last.km_from_current / max_km)

    v7 = clamp(t.km_from_home / max_km)
    v8 = clamp(c.tx_count_24h / max_tx)
    v9 = 1.0 if t.is_online else 0.0
    v10 = 1.0 if t.card_present else 0.0
    v11 = 0.0 if m.id in c.known_merchants else 1.0
    v12 = MCC_RISK.get(m.mcc, 0.5)
    v13 = clamp(m.avg_amount / max_merch)

    q = np.empty(14, dtype=np.float32)
    q[0] = v0
    q[1] = v1
    q[2] = v2
    q[3] = v3
    q[4] = v4
    q[5] = v5
    q[6] = v6
    q[7] = v7
    q[8] = v8
    q[9] = v9
    q[10] = v10
    q[11] = v11
    q[12] = v12
    q[13] = v13
    return q


# -----------------------------
# KNN
# -----------------------------
def knn(q):
    # Squared Euclidean distance:
    # ||x-q||^2 = ||x||^2 + ||q||^2 - 2*(x·q)
    q_norm_sq = float(np.dot(q, q))
    dists = get_distance_buffer()
    np.dot(X, q, out=dists)
    dists *= -2.0
    dists += X_NORM_SQ
    dists += q_norm_sq

    idx = np.argpartition(dists, K - 1)[:K]

    frauds = np.sum(y[idx])
    score = frauds / K

    return bool(score < THRESHOLD), float(score)


# -----------------------------
# ENDPOINTS
# -----------------------------
@app.get("/ready")
async def ready():
    if IS_READY:
        return {"status": "ok"}

    content = {"status": "starting"}
    if STARTUP_ERROR is not None:
        content["error"] = STARTUP_ERROR

    return JSONResponse(status_code=503, content=content)


@app.post("/fraud-score")
async def fraud_score(payload: FraudRequest):
    q = vectorize(payload)
    approved, score = knn(q)

    return {"approved": approved, "fraud_score": score}


# -----------------------------
# STARTUP
# -----------------------------
@app.on_event("startup")
def startup():
    global IS_READY, STARTUP_ERROR

    IS_READY = False
    STARTUP_ERROR = None
    try:
        load_configs()
        load_data()
        warmup()
        IS_READY = True
    except Exception as exc:
        STARTUP_ERROR = str(exc)
        raise


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=9999,
        reload=False,
        access_log=False,
        workers=1,
    )
