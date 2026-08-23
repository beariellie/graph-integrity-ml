"""
Initialize the graph_integrity Postgres schema.

WHY a Python script (not a raw .sql file):
  - Idempotent (CREATE TABLE IF NOT EXISTS) — safe to re-run.
  - Uses DATABASE_URL env var so we can retarget without editing code.
  - Verifies via SELECT after — logs what it made.
  - Ships with `--drop` for the "start-clean" case.

Prereqs:
  cd docker && docker-compose up -d   # postgres + redis must be healthy

Usage:
  python scripts/init_db.py           # create tables (safe to re-run)
  python scripts/init_db.py --drop    # nuke + rebuild (destroys data)
"""

from __future__ import annotations

import argparse
import os
import sys

import psycopg

# WHY a single connection string (12-factor pattern):
#   In production this comes from env / secrets manager. Locally we default to
#   the docker-compose values so `python scripts/init_db.py` "just works".
DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"


# =============================================================================
# SCHEMA
# =============================================================================
# WHY heredoc SQL (not many small execute calls):
#   Postgres runs a single multi-statement string in one round-trip, so this
#   is faster AND makes the schema readable as ONE thing you can eyeball.
#   All statements are IF NOT EXISTS, so re-running is a no-op.
SCHEMA_SQL = """
-- =========================================================================
-- nodes: one row per user in the BOND-Weibo graph
-- =========================================================================
CREATE TABLE IF NOT EXISTS nodes (
    -- WHY INTEGER (not BIGINT / UUID):
    --   Weibo has 8,405 nodes. INT max = 2.1B. Even at 100k× scale we're
    --   safe. INT is 4 bytes vs BIGINT's 8 → smaller PK index → faster
    --   in-RAM lookups. Portfolio-tip: know your data before picking types.
    node_id     INTEGER PRIMARY KEY,

    -- WHY VARCHAR(10) + CHECK (not Postgres ENUM):
    --   ENUMs are painful to alter later (ADD VALUE requires migration
    --   choreography). CHECK constraints edit with a single ALTER TABLE.
    --   Small perf cost is negligible on 8k rows.
    split       VARCHAR(10) CHECK (split IN ('train', 'val', 'test')),

    -- WHY SMALLINT (not BOOLEAN):
    --   NULL = unlabeled (semi-supervised setup — most BOND nodes ARE labeled
    --   but we future-proof). SMALLINT lets us extend to multi-class labels
    --   (e.g., spam type) without a schema migration.
    label       SMALLINT CHECK (label IN (0, 1))
);

-- WHY index split separately:
--   Every training / evaluation query filters `WHERE split = 'train'` etc.
--   Sequential scan of 8k rows is fast, but this becomes essential the
--   moment we scale to T-Finance (39k) or bigger stretch datasets.
CREATE INDEX IF NOT EXISTS idx_nodes_split ON nodes(split);


-- =========================================================================
-- edges: one row per (src -> dst) graph edge
-- =========================================================================
CREATE TABLE IF NOT EXISTS edges (
    src_id      INTEGER NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    dst_id      INTEGER NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,

    -- WHY composite PK (no surrogate `edge_id`):
    --   (src_id, dst_id) is already unique for a simple graph — the PK
    --   enforces that AND indexes it. A surrogate id would waste 4 bytes/row
    --   × 407,963 rows = ~1.6 MB of pure overhead with no query benefit.
    PRIMARY KEY (src_id, dst_id)
);

-- WHY a SECOND index on dst_id:
--   The PK creates a B-tree ordered by (src_id, dst_id). Queries like
--   "who connects TO node X?" filter on dst_id alone — the PK index can't
--   help because dst_id is the SECOND key of a composite. We index it
--   separately so in-neighbor lookups stay O(log n).
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id);


-- =========================================================================
-- bond_features: the 400-d attribute vector per node, from the BOND dataset
-- =========================================================================
CREATE TABLE IF NOT EXISTS bond_features (
    node_id     INTEGER PRIMARY KEY
                REFERENCES nodes(node_id) ON DELETE CASCADE,

    -- WHY REAL[] array (not FLOAT8[], not long-form rows):
    --
    --   Long-form (node_id, feature_idx, value):
    --     8,405 nodes × 400 features = 3.36 M rows. Terrible: insert
    --     latency + join cost + Postgres row overhead (~24 bytes/row × 3.36M
    --     = 80 MB of overhead alone).
    --
    --   FLOAT8[] (double precision, 8 bytes/element):
    --     BOND features are already float32 in the source file. Storing as
    --     double doubles disk with no numerical gain.
    --
    --   REAL[] (float32, 4 bytes/element):
    --     8,405 rows × 400 elements × 4 B = ~13 MB total. Whole array loads
    --     as one column in one SELECT — direct into numpy.
    features    REAL[] NOT NULL,

    CHECK (array_length(features, 1) = 400)  -- fail-fast if a bad row lands
);


-- =========================================================================
-- structural_features: features WE compute (Week 2+), added incrementally
-- =========================================================================
-- WHY a SEPARATE table (not merged into bond_features or nodes):
--   Write cadence differs:
--     * bond_features   — written ONCE at ingest, never touched again
--     * structural      — written per-run (recompute after edge updates)
--     * nodes           — semi-immutable (labels can change if we re-label)
--   Coupling them into one table means each recompute rewrites unrelated
--   rows and inflates WAL. Splitting keeps the write footprint tight.
CREATE TABLE IF NOT EXISTS structural_features (
    node_id             INTEGER PRIMARY KEY
                        REFERENCES nodes(node_id) ON DELETE CASCADE,
    degree              INTEGER,
    pagerank            DOUBLE PRECISION,
    k_core              INTEGER,
    clustering_coeff    DOUBLE PRECISION,
    -- More columns added as we compute them in Week 2. Adding a column
    -- to a 8k-row table is instant in Postgres.

    computed_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- =========================================================================
-- predictions: model output history (append-only)
-- =========================================================================
-- WHY append-only (not one-row-per-node):
--   We need HISTORY. Every model run should leave an audit trail so we can:
--     * A/B compare xgboost_v3 vs graphsage_v1 offline
--     * Reproduce "what score did we give account X on 2026-08-15?"
--     * Detect drift by comparing distributions across timestamps
--   Overwriting would throw away all of that.
CREATE TABLE IF NOT EXISTS predictions (
    id          BIGSERIAL PRIMARY KEY,
    model_name  TEXT NOT NULL,
    node_id     INTEGER NOT NULL
                REFERENCES nodes(node_id) ON DELETE CASCADE,
    risk_score  DOUBLE PRECISION NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- WHY composite index (model_name, node_id, created_at DESC):
--   The one recurring query at serve-time is:
--     "give me the LATEST prediction for node X from model Y"
--   This 3-column index answers that with a single index-only scan:
--     WHERE model_name='graphsage_v1' AND node_id=42
--     ORDER BY created_at DESC LIMIT 1  ← DESC in the index avoids a sort
CREATE INDEX IF NOT EXISTS idx_predictions_lookup
    ON predictions(model_name, node_id, created_at DESC);
"""


DROP_SQL = """
DROP TABLE IF EXISTS predictions           CASCADE;
DROP TABLE IF EXISTS structural_features   CASCADE;
DROP TABLE IF EXISTS bond_features         CASCADE;
DROP TABLE IF EXISTS edges                 CASCADE;
DROP TABLE IF EXISTS nodes                 CASCADE;
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drop", action="store_true",
                        help="Drop all tables before creating (DESTRUCTIVE)")
    parser.add_argument(
        "--url",
        default=os.environ.get("DATABASE_URL", DEFAULT_DB_URL),
        help="Postgres connection URL (defaults to $DATABASE_URL or "
             "the local docker-compose stack).",
    )
    args = parser.parse_args()

    # WHY hide creds in log:
    #   Never print full connection strings. Even in dev, muscle memory.
    _, _, host_and_db = args.url.rpartition("@")
    print(f"[connect] {host_and_db}")

    # WHY context managers (with):
    #   Guarantee connection + cursor close even on exceptions. psycopg 3's
    #   `with conn` also handles transaction commit/rollback for us.
    with psycopg.connect(args.url) as conn:
        with conn.cursor() as cur:
            if args.drop:
                print("[drop]   dropping all tables (CASCADE)")
                cur.execute(DROP_SQL)

            print("[create] applying schema (idempotent)")
            cur.execute(SCHEMA_SQL)

            # Verify tables exist.
            cur.execute(
                """
                SELECT tablename FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename;
                """
            )
            tables = [row[0] for row in cur.fetchall()]
            print(f"[ok]     tables in public schema: {tables}")

            # Verify row counts (useful when re-running after ingest).
            for t in tables:
                cur.execute(f"SELECT COUNT(*) FROM {t};")
                (count,) = cur.fetchone()
                print(f"         {t:24s} {count:>10d} rows")

    return 0


if __name__ == "__main__":
    sys.exit(main())
