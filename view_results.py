#!/usr/bin/env python3
"""
view_results.py
---------------
Prints a summary table of all paper-trade cycles logged to paper_trading.db.

Usage:
    python view_results.py                      # summary of all cycles
    python view_results.py --date 2026-02-21    # filter to one target date
    python view_results.py --trades-only        # only rows where would_have_traded=1
    python view_results.py --db /path/to/other.db
"""

import sqlite3
import argparse
import os
import sys
from datetime import datetime


DB_FILE = os.path.join(os.path.dirname(__file__), "paper_trading.db")

# ── column widths ────────────────────────────────────────────────────────────
COL = {
    "timestamp":          19,
    "target_date":        11,
    "bucket_label":       16,
    "our_probability":     7,
    "market_probability":  7,
    "edge_cents":          7,
    "side":               10,
    "would_have_traded":   7,
    "limit_price":         8,
    "size_dollars":        8,
}

HEADER = (
    f"{'Timestamp':<{COL['timestamp']}} "
    f"{'TargetDate':<{COL['target_date']}} "
    f"{'Bucket':<{COL['bucket_label']}} "
    f"{'OurP':>{COL['our_probability']}} "
    f"{'MktP':>{COL['market_probability']}} "
    f"{'Edge¢':>{COL['edge_cents']}} "
    f"{'Side':<{COL['side']}} "
    f"{'Trade?':>{COL['would_have_traded']}} "
    f"{'LimPx':>{COL['limit_price']}} "
    f"{'Size$':>{COL['size_dollars']}}"
)

DIVIDER = "-" * len(HEADER)


def fmt_row(row: dict) -> str:
    ts = row["timestamp"][:19]  # trim microseconds
    traded = "YES" if row["would_have_traded"] else "no"
    lim = f"{row['limit_price']:.3f}" if row["limit_price"] is not None else "—"
    size = f"{row['size_dollars']:.2f}" if row["size_dollars"] is not None else "—"
    edge_sign = "+" if row["edge_cents"] >= 0 else ""

    return (
        f"{ts:<{COL['timestamp']}} "
        f"{row['target_date']:<{COL['target_date']}} "
        f"{row['bucket_label']:<{COL['bucket_label']}} "
        f"{row['our_probability']:>{COL['our_probability']}.1%} "
        f"{row['market_probability']:>{COL['market_probability']}.1%} "
        f"{edge_sign}{row['edge_cents']:>{COL['edge_cents'] - 1}.2f} "
        f"{row['side']:<{COL['side']}} "
        f"{traded:>{COL['would_have_traded']}} "
        f"{lim:>{COL['limit_price']}} "
        f"{size:>{COL['size_dollars']}}"
    )


def print_summary_stats(rows: list[dict]):
    total = len(rows)
    traded = [r for r in rows if r["would_have_traded"]]
    buy_yes = [r for r in traded if r["side"] == "BUY_YES"]
    buy_no  = [r for r in traded if r["side"] == "BUY_NO"]

    total_notional = sum(r["size_dollars"] for r in traded if r["size_dollars"])
    avg_edge = (
        sum(r["edge_cents"] for r in traded) / len(traded) if traded else 0
    )

    # Unique cycles = unique (timestamp, market_question) pairs
    cycles = len({(r["timestamp"][:19], r["market_question"]) for r in rows})

    print()
    print("══ Summary ═════════════════════════════════════════════════════")
    print(f"  Cycles logged          : {cycles}")
    print(f"  Bucket rows total      : {total}")
    print(f"  Would-have-traded rows : {len(traded)}")
    print(f"    BUY_YES              : {len(buy_yes)}")
    print(f"    BUY_NO               : {len(buy_no)}")
    print(f"  Total notional ($)     : {total_notional:.2f}")
    print(f"  Avg edge on signals (¢): {avg_edge:.2f}")
    if traded:
        best = max(traded, key=lambda r: r["edge_cents"])
        print(f"  Best edge signal       : {best['edge_cents']:.2f}¢  "
              f"({best['side']} {best['bucket_label']} on {best['target_date']})")
    print("════════════════════════════════════════════════════════════════")
    print()


def load_rows(db_path: str, date_filter: str | None, trades_only: bool) -> list[dict]:
    if not os.path.exists(db_path):
        print(f"Database not found: {db_path}")
        print("Run the bot at least once with --dry-run to create it.")
        sys.exit(1)

    query = "SELECT * FROM trade_cycles"
    conditions = []
    params = []

    if date_filter:
        conditions.append("target_date = ?")
        params.append(date_filter)
    if trades_only:
        conditions.append("would_have_traded = 1")

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY timestamp ASC, bucket_label ASC"

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(query, params)
        return [dict(r) for r in cur.fetchall()]


def group_by_market(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows by (timestamp[:19], market_question) for display."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        key = f"{r['timestamp'][:19]}  |  {r['market_question']}"
        groups.setdefault(key, []).append(r)
    return groups


def main():
    parser = argparse.ArgumentParser(description="View paper trading results")
    parser.add_argument("--db", default=DB_FILE, help="Path to paper_trading.db")
    parser.add_argument("--date", default=None, help="Filter by target date (YYYY-MM-DD)")
    parser.add_argument("--trades-only", action="store_true",
                        help="Show only rows where a trade would have been placed")
    args = parser.parse_args()

    rows = load_rows(args.db, args.date, args.trades_only)

    if not rows:
        print("No records found matching your filters.")
        sys.exit(0)

    groups = group_by_market(rows)

    for group_key, group_rows in groups.items():
        print()
        print(f"  Cycle: {group_key}")
        print(DIVIDER)
        print(HEADER)
        print(DIVIDER)
        for r in group_rows:
            print(fmt_row(r))
        print(DIVIDER)

    print_summary_stats(rows)


if __name__ == "__main__":
    main()
