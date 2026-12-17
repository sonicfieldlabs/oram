"""Outcomes for actions. Keep the text interface for terminal and older clients."""

from enum import Enum


class Outcome(str, Enum):
    REJECTED = "rejected"
    CONFIRM = "needs_confirmation"
    QUEUED = "queued"
    COMMITTED = "committed"
    CANCELLED = "cancelled"
    UNCHANGED = "unchanged"


class ActionResult(str):
    """A display message with a machine-readable outcome and write set."""

    outcome: Outcome
    changed: tuple[str, ...]
    error: str

    def __new__(cls, message: str, outcome=Outcome.COMMITTED, *, changed=(), error="", job_id="", target=None,
                source=None, state="", description=""):
        result = super().__new__(cls, message)
        result.outcome = outcome
        result.changed = tuple(changed)
        result.error = error
        result.job_id, result.target, result.source = job_id, target, source
        result.job_state, result.description = state, description
        return result

    @classmethod
    def reject(cls, message: str, error=""):
        return cls(message, Outcome.REJECTED, error=error)

    @property
    def status(self) -> str:
        if self.outcome == Outcome.CANCELLED:
            return "cancelled"
        return "error" if self.outcome == Outcome.REJECTED else "ok"

    def payload(self) -> dict:
        return {
            "status": self.status,
            "outcome": self.outcome.value,
            "message": str(self),
            "changed": list(self.changed),
            **({"job_id": self.job_id, "target": self.target, "source": self.source,
                "state": self.job_state, "description": self.description} if self.job_id else {}),
            **({"error": self.error} if self.error else {}),
        }
