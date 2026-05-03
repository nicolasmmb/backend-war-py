import gzip
import json
import os
from datetime import datetime
from typing import List, Optional

import numpy as np
from fastapi import FastAPI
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

app = FastAPI()

X = None
y = None
MCC_RISK = {}
NORM = {}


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
    global X, y

    if not os.path.exists(VECTORS_FILE):
        convert_dataset()

    X = np.load(VECTORS_FILE, mmap_mode="r")
    y = np.load(LABELS_FILE, mmap_mode="r")

    print("Dataset carregado:", X.shape)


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

    return np.array(
        [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13], dtype=np.float32
    )


# -----------------------------
# KNN
# -----------------------------
def knn(q):
    diff = X - q
    dists = np.sum(diff * diff, axis=1)

    idx = np.argpartition(dists, K - 1)[:K]

    frauds = np.sum(y[idx])
    score = frauds / K

    return bool(score < THRESHOLD), float(score)


# -----------------------------
# ENDPOINTS
# -----------------------------
@app.get("/ready")
def ready():
    return {"status": "ok"}


@app.post("/fraud-score")
def fraud_score(payload: FraudRequest):
    q = vectorize(payload)
    approved, score = knn(q)

    return {"approved": approved, "fraud_score": score}


# -----------------------------
# STARTUP
# -----------------------------
@app.on_event("startup")
def startup():
    load_configs()
    load_data()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=9999)
