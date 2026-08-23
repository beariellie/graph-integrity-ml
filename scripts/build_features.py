"""
Compute structural features (degree, pagerank, k-core, clustering) and write
them into the `structural_features` table.

Prereqs:
  1) docker stack running     (cd docker && docker-compose up -d)
  2) schema initialized       (python scripts/init_db.py)
  3) data ingested            (python scripts/ingest_data.py)

Usage:
  python scripts/build_features.py            # compute + upsert
  python scripts/build_features.py --reset    # TRUNCATE structural_features first

WHY this is a THIN wrapper (real logic in src/data/features.py):
  Keeps the algorithm reusable from notebooks / tests. Persistence + CLI is a
  separate responsibility.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import networkx as nx
import psycopg

# WHY sys.path fiddle:
#   No pyproject/pip-install of the src package yet — for a portfolio project
#   we keep it simple. When the project gets a `pip install -e .` we'll drop
#   this shim.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.features import compute_all, summarize  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"


def load_graph_from_postgres(url: str) -> nx.Graph:
    """Pull nodes + edges from Postgres, return an undirected NetworkX graph."""
    # WHY raw psycopg (not pd.read_sql):
    #   pandas emits a warning if you don't use SQLAlchemy. We only need
    #   two columns as Python lists — raw cursor is faster + warning-free.
    print(f"[db] pulling nodes + edges")
    t = time.time()
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute("SELECT node_id FROM nodes")
        node_ids = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT src_id, dst_id FROM edges")
        edge_pairs = cur.fetchall()
    print(f"[db]   {len(node_ids)} nodes, {len(edge_pairs)} edge-rows in {time.time() - t:.2f}s")

    G = nx.Graph()
    G.add_nodes_from(node_ids)
    # NetworkX dedupes both directions automatically for an undirected Graph.
    G.add_edges_from(edge_pairs)
    print(f"[graph] {G.number_of_nodes()} nodes, {G.number_of_edges()} unique undirected edges")
    return G


def upsert_features(url: str, rows, reset: bool) -> None:
    """Write feature rows into `structural_features` via COPY."""
    with psycopg.connect(url) as conn:
        with conn.cursor() as cur:
            if reset:
                print("[db] TRUNCATE structural_features")
                cur.execute("TRUNCATE structural_features RESTART IDENTITY;")

            # WHY the delete-then-copy pattern (not ON CONFLICT):
            #   Postgres COPY doesn't natively support UPSERT. Simplest path:
            #   truncate + insert-fresh. Alternative would be COPY into a
            #   TEMP table then MERGE — extra complexity for no benefit here
            #   because this recompute is expected to be a full rewrite.
            if not reset:
                cur.execute("DELETE FROM structural_features;")

            t = time.time()
            with cur.copy(
                "COPY structural_features (node_id, degree, pagerank, k_core, clustering_coeff) "
                "FROM STDIN"
            ) as cp:
                for r in rows:
                    cp.write_row((r.node_id, r.degree, r.pagerank, r.k_core, r.clustering_coeff))
            print(f"[db] wrote {len(rows)} rows in {time.time() - t:.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("DATABASE_URL", DEFAULT_DB_URL))
    parser.add_argument("--reset", action="store_true",
                        help="TRUNCATE structural_features before writing")
    args = parser.parse_args()

    G = load_graph_from_postgres(args.url)
    rows = compute_all(G)
    print(f"[summary] {summarize(rows)}")
    upsert_features(args.url, rows, reset=args.reset)

    # Verify
    with psycopg.connect(args.url) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM structural_features")
        (n,) = cur.fetchone()
        cur.execute("""
            SELECT AVG(degree), AVG(pagerank), AVG(k_core), AVG(clustering_coeff)
            FROM structural_features
        """)
        avg_deg, avg_pr, avg_kc, avg_cc = cur.fetchone()
        print(f"[ok] structural_features: {n} rows")
        print(f"     avg_deg={avg_deg:.2f}  avg_pr={avg_pr:.6f}  "
              f"avg_kc={avg_kc:.2f}  avg_cc={avg_cc:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
