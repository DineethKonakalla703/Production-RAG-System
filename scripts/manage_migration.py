"""Administrative CLI for inspecting, migrating, and safely rolling back ChromaDB collections.

Usage:
    python scripts/manage_migration.py status [--persist-dir data/chroma] [--collection rag_documents]
    python scripts/manage_migration.py migrate [--persist-dir data/chroma] [--collection rag_documents]
    python scripts/manage_migration.py rollback [--persist-dir data/chroma] [--collection rag_documents] [--discard-newer]
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.vector_store import (
    VectorStoreManager,
    UnsafeRollbackError,
    EmbeddingIdentityMismatchError,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage ChromaDB embedding identity migrations and safe rollbacks."
    )
    parser.add_argument(
        "action",
        choices=["status", "migrate", "rollback"],
        help="Administrative operation to execute.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=None,
        help="Optional ChromaDB directory override (defaults to CHROMA_PERSIST_DIR).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Optional base collection name override (defaults to CHROMA_COLLECTION_NAME).",
    )
    parser.add_argument(
        "--discard-newer",
        action="store_true",
        help="(rollback only) Explicitly allow discarding post-migration documents if incompatible with target collection.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    args = parser.parse_args(argv)
    settings = get_settings()
    persist_dir = args.persist_dir or settings.CHROMA_PERSIST_DIR
    collection_name = args.collection or settings.CHROMA_COLLECTION_NAME

    if args.action == "status":
        try:
            store = VectorStoreManager(
                persist_dir=persist_dir,
                collection_name=collection_name,
                auto_migrate=False,
            )
            payload = store.inspect_collection_embedding_state()
        except EmbeddingIdentityMismatchError as exc:
            payload = {"status": "mismatch", "detail": str(exc)}
            print(json.dumps(payload, indent=2) if args.as_json else f"[MISMATCH] {exc}")
            return 2

        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Base Collection:      {payload['base_collection']}")
            print(f"Active Collection:    {payload['collection_name']}")
            print(f"Previous Collection:  {payload['previous_collection']}")
            print(f"Rollback Pinned:      {payload['rollback_pinned']}")
            print(f"Post-Mig Drift Docs:  {payload['post_migration_doc_drift']}")
            print(f"Chunk Count:          {payload['count']} (dim={payload['actual_dim']})")
            print(f"Migration State:      {payload['migration_state']}")
        return 0

    if args.action == "migrate":
        store = VectorStoreManager(
            persist_dir=persist_dir,
            collection_name=collection_name,
            auto_migrate=False,
            check_compatibility=False,
        )
        res = store.migrate_collection_embeddings(backup_tag="manual")
        print(json.dumps(res, indent=2) if args.as_json else f"[MIGRATED] {res}")
        return 0

    if args.action == "rollback":
        store = VectorStoreManager(
            persist_dir=persist_dir,
            collection_name=collection_name,
            auto_migrate=False,
            check_compatibility=False,
        )

        try:
            res = store.rollback_migration(
                preserve_newer_docs=not args.discard_newer,
                allow_discard_newer=args.discard_newer,
            )
        except (UnsafeRollbackError, RuntimeError) as exc:
            print(json.dumps({"status": "refused", "detail": str(exc)}, indent=2) if args.as_json else f"[ERROR] {exc}", file=sys.stderr)
            return 1

        print(json.dumps(res, indent=2) if args.as_json else f"[ROLLED BACK] {res}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
