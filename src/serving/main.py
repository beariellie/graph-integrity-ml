"""
FastAPI serving app — three endpoints, all backed by Redis + Postgres + FAISS.

Endpoints:
  GET  /health           liveness + component status
  POST /score            {account_id, model} → risk score
  POST /similar          {account_id, k}     → top-K nearest accounts

Startup loads:
  * XGBoost model         from models/xgb_baseline.pkl
  * GraphSAGE model       from models/graphsage.pt
  * GraphSAGE embeddings  from models/graphsage_emb.npy   (for /similar)
  * FAISS HNSW index      from models/graphsage_faiss.index
  * Postgres pool         DATABASE_URL (default: local docker-compose)
  * Redis                 REDIS_URL    (default: local docker-compose)

Run locally:
  # ensure docker stack + all models present
  source .venv/bin/activate
  uvicorn src.serving.main:app --host 0.0.0.0 --port 8080 --reload

Interactive docs: http://localhost:8080/docs
"""

from __future__ import annotations

import os
import pickle
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import psycopg
import torch
from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inference.retriever import FaissHNSWRetriever  # noqa: E402
from src.models.graphsage import GraphSAGE, GraphSAGEConfig  # noqa: E402
from src.serving.cache import Cache  # noqa: E402
from src.serving.schemas import (  # noqa: E402
    HealthResponse, ScoreRequest, ScoreResponse,
    SimilarNeighbor, SimilarRequest, SimilarResponse,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DB_URL = os.environ.get("DATABASE_URL", "postgresql://graph:graph@localhost:5432/graph_integrity")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


# =============================================================================
# STATE — loaded at startup, held in a module-level dict
# =============================================================================
# WHY a dict (not multiple globals):
#   Keeps the "load at startup" surface in one place. Also easier to reset
#   for tests.
STATE: dict = {}


# =============================================================================
# LIFECYCLE — load models when the app starts
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at boot (before serving), and once at shutdown (after last request).

    WHY use FastAPI's lifespan context (not @app.on_event):
      on_event was deprecated in FastAPI 0.100+. Lifespan is the modern
      pattern and gives us tear-down for free.
    """
    print("[startup] loading models + wiring dependencies")

    # XGBoost baseline
    xgb_path = MODELS_DIR / "xgb_baseline.pkl"
    if xgb_path.exists():
        with open(xgb_path, "rb") as f:
            STATE["xgb"] = pickle.load(f)
        print(f"[startup] xgb loaded from {xgb_path}")

    # GraphSAGE
    gs_path = MODELS_DIR / "graphsage.pt"
    if gs_path.exists():
        ckpt = torch.load(gs_path, weights_only=False, map_location="cpu")
        cfg = GraphSAGEConfig(**ckpt["config"])
        model = GraphSAGE(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        STATE["graphsage"] = model
        STATE["graphsage_cfg"] = cfg
        print(f"[startup] graphsage loaded from {gs_path} ({cfg.in_channels}->{cfg.hidden_channels}->{cfg.out_channels})")

    # Precomputed GraphSAGE embeddings — used for /similar
    emb_path = MODELS_DIR / "graphsage_emb.npy"
    if emb_path.exists():
        STATE["emb"] = np.load(emb_path)
        print(f"[startup] embeddings loaded {STATE['emb'].shape}")

    # FAISS
    idx_path = MODELS_DIR / "graphsage_faiss.index"
    if idx_path.exists():
        STATE["faiss"] = FaissHNSWRetriever.load(idx_path)
        print(f"[startup] faiss loaded ({STATE['faiss'].index.ntotal} vectors)")

    # Cache + DB
    STATE["cache"] = Cache(REDIS_URL)
    STATE["db_url"] = DB_URL

    yield  # <-- app runs here

    print("[shutdown] bye")


app = FastAPI(
    title="Graphml-fake-account-detection",
    description="Fake-account risk scoring + similar-account retrieval on the BOND-Weibo graph.",
    lifespan=lifespan,
)


# =============================================================================
# HELPERS
# =============================================================================
def _load_node_features(account_id: int) -> np.ndarray | None:
    """Fetch (structural + bond) features for one account as (1, 404) numpy."""
    with psycopg.connect(STATE["db_url"]) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT sf.degree, sf.pagerank, sf.k_core, sf.clustering_coeff,
                   bf.features
            FROM structural_features sf
            JOIN bond_features       bf USING (node_id)
            WHERE sf.node_id = %s
            """,
            (account_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    struct = np.array(row[:4], dtype=np.float32)
    bond = np.array(row[4], dtype=np.float32)
    return np.concatenate([struct, bond]).reshape(1, -1)


# =============================================================================
# ENDPOINTS
# =============================================================================
@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness + component status. Lets you tell if it's your model or Redis
    that's broken when things go wrong."""
    return HealthResponse(
        status="ok",
        postgres=_pg_ok(),
        redis=STATE["cache"].ping(),
        xgb_loaded=("xgb" in STATE),
        graphsage_loaded=("graphsage" in STATE),
        faiss_loaded=("faiss" in STATE),
    )


def _pg_ok() -> bool:
    try:
        with psycopg.connect(STATE["db_url"], connect_timeout=1) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone()[0] == 1
    except Exception:
        return False


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    """Return the risk score for one account."""
    cache: Cache = STATE["cache"]
    cached_score = cache.get_score(req.account_id, req.model)
    if cached_score is not None:
        return ScoreResponse(account_id=req.account_id, model=req.model,
                             risk_score=cached_score, cached=True)

    x = _load_node_features(req.account_id)
    if x is None:
        raise HTTPException(status_code=404, detail=f"account_id {req.account_id} not found")

    if req.model == "xgboost":
        if "xgb" not in STATE:
            raise HTTPException(status_code=503, detail="xgb model not loaded")
        p = float(STATE["xgb"].predict_proba(x)[0, 1])
    else:  # graphsage
        # WHY note: single-node GraphSAGE inference technically needs the
        # node's neighborhood — for correct scoring we'd re-run the model
        # on the full graph. Simplification: return the precomputed
        # embedding-space prediction. Production would run a proper subgraph
        # inference. We flag this in the response by NOT caching if it's approximate.
        raise HTTPException(status_code=501,
                            detail="graphsage single-node inference not implemented in MVP "
                                   "(needs neighborhood — offline precompute recommended)")

    cache.set_score(req.account_id, req.model, p)
    return ScoreResponse(account_id=req.account_id, model=req.model,
                         risk_score=p, cached=False)


@app.post("/similar", response_model=SimilarResponse)
def similar(req: SimilarRequest):
    """Return the top-K most similar accounts by GraphSAGE embedding cosine similarity."""
    if "faiss" not in STATE or "emb" not in STATE:
        raise HTTPException(status_code=503, detail="FAISS or embeddings not loaded")

    cache: Cache = STATE["cache"]
    cached = cache.get_similar(req.account_id, req.k)
    if cached is not None:
        neighbors = [SimilarNeighbor(**n) for n in cached]
        return SimilarResponse(account_id=req.account_id, k=req.k,
                               neighbors=neighbors, cached=True)

    emb = STATE["emb"]
    if req.account_id >= emb.shape[0]:
        raise HTTPException(status_code=404, detail=f"account_id {req.account_id} not found")

    # WHY search k+1 and drop self:
    #   The query point itself is always the top-1 hit at distance ~1.0.
    #   User asked for k SIMILAR (excluding self), so we search k+1 and
    #   strip the self match.
    query = emb[req.account_id].reshape(1, -1)
    dist, ids = STATE["faiss"].search(query, k=req.k + 1)
    dist, ids = dist[0], ids[0]
    pairs = [(int(i), float(d)) for i, d in zip(ids, dist) if int(i) != req.account_id][: req.k]
    neighbors = [SimilarNeighbor(account_id=i, cosine_similarity=round(d, 4)) for i, d in pairs]

    cache.set_similar(req.account_id, req.k,
                      [n.model_dump() for n in neighbors])
    return SimilarResponse(account_id=req.account_id, k=req.k,
                           neighbors=neighbors, cached=False)
