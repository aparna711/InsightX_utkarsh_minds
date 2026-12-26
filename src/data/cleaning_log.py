"""Structured audit log for every data quality detection and cleaning decision."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CleaningLogEntry:
    """Single recorded data-cleaning decision."""

    table_name: str
    column_name: str | None
    issue_type: str
    action_taken: str
    rows_affected: int
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class CleaningLog:
    """Collects, summarizes, and exports cleaning decisions across tables."""

    def __init__(self) -> None:
        self._entries: list[CleaningLogEntry] = []

    @property
    def entries(self) -> list[CleaningLogEntry]:
        """Return a shallow copy of recorded log entries."""
        return list(self._entries)

    def record(
        self,
        table_name: str,
        column_name: str | None,
        issue_type: str,
        action_taken: str,
        rows_affected: int,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> CleaningLogEntry:
        """Append a new cleaning decision to the log."""
        entry = CleaningLogEntry(
            table_name=table_name,
            column_name=column_name,
            issue_type=issue_type,
            action_taken=action_taken,
            rows_affected=int(rows_affected),
            reason=reason,
            details=details or {},
        )
        self._entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Serialize all entries to dictionaries."""
        return [asdict(entry) for entry in self._entries]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert log entries to a pandas DataFrame for inspection or UI display."""
        if not self._entries:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "table_name",
                    "column_name",
                    "issue_type",
                    "action_taken",
                    "rows_affected",
                    "reason",
                    "details",
                ]
            )
        rows = self.to_dicts()
        return pd.DataFrame(rows)[
            [
                "timestamp",
                "table_name",
                "column_name",
                "issue_type",
                "action_taken",
                "rows_affected",
                "reason",
                "details",
            ]
        ]

    def to_json(self, output_path: str | Path | None = None) -> str:
        """Serialize log entries to formatted JSON and optionally write to disk."""
        payload = json.dumps(self.to_dicts(), indent=2, default=str)
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload, encoding="utf-8")
        return payload

    def summary(self) -> dict[str, Any]:
        """Return aggregated counts and human-readable explanations."""
        by_table: dict[str, int] = {}
        by_issue: dict[str, int] = {}
        total_rows_affected = 0

        for entry in self._entries:
            by_table[entry.table_name] = by_table.get(entry.table_name, 0) + 1
            by_issue[entry.issue_type] = by_issue.get(entry.issue_type, 0) + 1
            total_rows_affected += entry.rows_affected

        return {
            "total_decisions": len(self._entries),
            "total_rows_affected": total_rows_affected,
            "decisions_by_table": by_table,
            "decisions_by_issue_type": by_issue,
        }
