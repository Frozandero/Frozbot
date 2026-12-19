"""Pause a provider after it reports a spent quota or budget, until the reset."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def next_utc_midnight(now: Optional[datetime] = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def parse_reset_time(value: object) -> Optional[datetime]:
    """Parse an ISO 8601 reset instant such as 2026-12-20T00:00:00.000Z."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class SpendPause:
    """Remembers until when a provider should be skipped."""

    def __init__(self, provider_name: str):
        self.provider_name = provider_name
        self.until: Optional[datetime] = None

    def active(self) -> bool:
        if self.until is None:
            return False
        if datetime.now(timezone.utc) >= self.until:
            self.until = None
            return False
        return True

    def pause(self, until: Optional[datetime], reason: str, request_id: Optional[str] = None) -> None:
        now = datetime.now(timezone.utc)
        if until is None or until <= now:
            until = next_utc_midnight(now)
        self.until = until
        logger.warning(
            "provider_spend_limit_reached",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "reason": reason,
                "paused_until": until.isoformat(),
            },
        )
