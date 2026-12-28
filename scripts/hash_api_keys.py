"""One-time migration: replace plaintext tenant API keys with their SHA-256 hashes.

Run once after upgrading, against the existing database:

    python scripts/hash_api_keys.py

Existing tenants keep using the same key they already have; only what is stored
changes. Plaintext keys are 32 hex characters (secrets.token_hex(16)); hashes
are 64, so rows that are already hashed are skipped and the script is safe to
re-run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distriquery.db.models import Tenant  # noqa: E402
from distriquery.db.session import SessionLocal  # noqa: E402
from distriquery.security import hash_api_key  # noqa: E402

HASH_LENGTH = 64


def main():
    db = SessionLocal()
    try:
        migrated = 0
        for tenant in db.query(Tenant).all():
            if len(tenant.api_key) != HASH_LENGTH:
                tenant.api_key = hash_api_key(tenant.api_key)
                migrated += 1
        db.commit()
        print(f"Hashed {migrated} tenant API key(s).")
    finally:
        db.close()


if __name__ == "__main__":
    main()
