"""
Clear stored messages that have passed their retention period.

    python -m tools.cleanup              # counts only, deletes nothing
    python -m tools.cleanup --confirm    # deletes

Rows written before week 4 have no expiry and are never deleted, by this command or by startup.
"""
import argparse
import sys

from config import RETENTION_DAYS
from db import crud
from db import database
from db.database import AnalysisLog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Delete stored messages past their retention period.")
    parser.add_argument("--confirm", action="store_true", help="actually delete; without it, only counts")
    args = parser.parse_args(argv)

    with database.SessionLocal() as db:
        total = db.query(AnalysisLog).count()
        kept_forever = db.query(AnalysisLog).filter(AnalysisLog.expires_at.is_(None)).count()
        expired = crud.count_expired(db)
        print(f"rows in the database: {total}")
        print(f"  written before retention existed, never deleted automatically: {kept_forever}")
        print(f"  past their {RETENTION_DAYS}-day retention: {expired}")
        if not args.confirm:
            print("nothing was deleted. Run again with --confirm to delete the rows counted above.")
            return 1
        if not expired:
            print("nothing to delete.")
            return 0
        gone = crud.delete_expired(db)
        print(f"deleted {gone} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
