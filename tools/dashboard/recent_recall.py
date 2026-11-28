from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class RecentRecall:
    request_id: str
    workspace_id: str | None
    kind: str
    preview: str
    # The trace event's own timestamp: a datetime from Postgres, an
    # ISO-style string from SQLite.
    created_at: datetime | str | None
