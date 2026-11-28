from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RecentRecall:
    request_id: str
    workspace_id: str | None
    kind: str
    preview: str
    created_at: object
