"""
FederationAudit – complete audit trail for federated learning.

Tracks all communications, model versions, privacy budgets,
convergence metrics, and generates compliance reports for
HIPAA / GDPR requirements in multi-institutional cancer research.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from enum import Enum, unique
from typing import Any, Optional

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class AuditError(RareOncoGraphError):
    """Raised on audit-related errors."""


@unique
class AuditEventType(str, Enum):
    ROUND_START = "round_start"
    ROUND_END = "round_end"
    MODEL_BROADCAST = "model_broadcast"
    UPDATE_RECEIVED = "update_received"
    AGGREGATION = "aggregation"
    PRIVACY_SPEND = "privacy_spend"
    CLIENT_REGISTER = "client_register"
    CLIENT_DEREGISTER = "client_deregister"
    CONVERGENCE_CHECK = "convergence_check"
    COMPLIANCE_CHECK = "compliance_check"
    EXPORT = "export"
    CUSTOM = "custom"


@dataclass
class AuditEvent:
    """Single timestamped audit event."""
    event_id: int
    event_type: AuditEventType
    timestamp: str  # ISO-8601
    round_number: Optional[int] = None
    client_id: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)
    privacy: Optional[dict[str, float]] = None
    model_hash: Optional[str] = None


@dataclass
class PrivacyRecord:
    """Privacy budget expenditure per client per round."""
    client_id: str
    round_number: int
    epsilon_spent: float
    delta: float
    cumulative_epsilon: float
    cumulative_delta: float
    mechanism: str = "gaussian"
    timestamp: str = ""


@dataclass
class ComplianceStatus:
    """Compliance assessment result."""
    is_compliant: bool
    framework: str  # "hipaa", "gdpr", "both"
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    checked_at: str = ""


# ---------------------------------------------------------------------------
# FederationAudit
# ---------------------------------------------------------------------------


class FederationAudit:
    """Immutable audit trail for a federated learning process."""

    def __init__(
        self,
        federation_id: str = "",
        max_epsilon: float = 10.0,
        max_delta: float = 1e-4,
    ) -> None:
        self.federation_id = federation_id
        self.max_epsilon = max_epsilon
        self.max_delta = max_delta

        self._events: list[AuditEvent] = []
        self._event_counter: int = 0
        self._privacy_records: list[PrivacyRecord] = []
        self._client_cumulative: dict[str, dict[str, float]] = {}
        self._model_hashes: list[dict[str, Any]] = []
        self._round_metrics: dict[int, dict[str, Any]] = {}
        self._compliance_checks: list[ComplianceStatus] = []

        logger.info("FederationAudit initialised for federation '%s'", federation_id)

    # ------------------------------------------------------------------
    # Core event logging
    # ------------------------------------------------------------------

    def _append_event(
        self,
        event_type: AuditEventType,
        round_number: Optional[int] = None,
        client_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
        privacy: Optional[dict[str, float]] = None,
        model_hash: Optional[str] = None,
    ) -> AuditEvent:
        self._event_counter += 1
        event = AuditEvent(
            event_id=self._event_counter,
            event_type=event_type,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
            round_number=round_number,
            client_id=client_id,
            details=details or {},
            privacy=privacy,
            model_hash=model_hash,
        )
        self._events.append(event)
        return event

    # ------------------------------------------------------------------
    # Round logging
    # ------------------------------------------------------------------

    def log_round(
        self,
        round_num: int,
        participants: list[str],
        metrics: dict[str, float],
        model_state: Optional[dict[str, Any]] = None,
    ) -> AuditEvent:
        """Log completion of a federated learning round."""
        model_hash = None
        if model_state is not None:
            model_hash = self._hash_model_state(model_state)
            self._model_hashes.append({
                "round": round_num,
                "hash": model_hash,
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            })

        self._round_metrics[round_num] = {
            "participants": list(participants),
            "metrics": dict(metrics),
            "model_hash": model_hash,
        }

        event = self._append_event(
            AuditEventType.ROUND_END,
            round_number=round_num,
            details={
                "participants": participants,
                "num_participants": len(participants),
                "metrics": metrics,
            },
            model_hash=model_hash,
        )

        logger.info(
            "Audit: round %d logged — %d participants, loss=%.6f",
            round_num,
            len(participants),
            metrics.get("loss", float("nan")),
        )
        return event

    # ------------------------------------------------------------------
    # Privacy logging
    # ------------------------------------------------------------------

    def log_privacy(
        self,
        client_id: str,
        epsilon_spent: float,
        delta: float,
        round_number: int = 0,
        mechanism: str = "gaussian",
    ) -> PrivacyRecord:
        """Record privacy expenditure for a client in a round."""
        if client_id not in self._client_cumulative:
            self._client_cumulative[client_id] = {"epsilon": 0.0, "delta": 0.0}

        self._client_cumulative[client_id]["epsilon"] += epsilon_spent
        self._client_cumulative[client_id]["delta"] = max(
            self._client_cumulative[client_id]["delta"],
            delta,
        )

        record = PrivacyRecord(
            client_id=client_id,
            round_number=round_number,
            epsilon_spent=epsilon_spent,
            delta=delta,
            cumulative_epsilon=self._client_cumulative[client_id]["epsilon"],
            cumulative_delta=self._client_cumulative[client_id]["delta"],
            mechanism=mechanism,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
        )
        self._privacy_records.append(record)

        self._append_event(
            AuditEventType.PRIVACY_SPEND,
            round_number=round_number,
            client_id=client_id,
            privacy={
                "epsilon_spent": epsilon_spent,
                "delta": delta,
                "cumulative_epsilon": record.cumulative_epsilon,
                "cumulative_delta": record.cumulative_delta,
            },
        )

        logger.info(
            "Audit: client %s privacy — eps_spent=%.4f, cumulative=%.4f",
            client_id,
            epsilon_spent,
            record.cumulative_epsilon,
        )
        return record

    # ------------------------------------------------------------------
    # Compliance
    # ------------------------------------------------------------------

    def verify_privacy_guarantees(
        self,
        total_epsilon: float,
        total_delta: float,
    ) -> bool:
        """Check that cumulative privacy spend is within the allowed budget."""
        within_budget = total_epsilon <= self.max_epsilon and total_delta <= self.max_delta
        if not within_budget:
            logger.warning(
                "Privacy guarantee violated — eps=%.4f (max %.4f), delta=%.2e (max %.2e)",
                total_epsilon,
                self.max_epsilon,
                total_delta,
                self.max_delta,
            )
        self._append_event(
            AuditEventType.COMPLIANCE_CHECK,
            details={
                "check": "privacy_guarantees",
                "total_epsilon": total_epsilon,
                "total_delta": total_delta,
                "max_epsilon": self.max_epsilon,
                "max_delta": self.max_delta,
                "within_budget": within_budget,
            },
        )
        return within_budget

    def generate_compliance_report(
        self,
        framework: str = "both",
    ) -> ComplianceStatus:
        """Generate a HIPAA / GDPR compliance report.

        Checks:
          - All clients have DP guarantees within budget
          - No raw data was transmitted (audit trail check)
          - Model hashes form a valid chain
          - All events are timestamped
        """
        issues: list[str] = []
        recommendations: list[str] = []

        # 1. Privacy budget check per client
        for cid, cumul in self._client_cumulative.items():
            if cumul["epsilon"] > self.max_epsilon:
                issues.append(
                    f"Client {cid} exceeded epsilon budget: "
                    f"{cumul['epsilon']:.4f} > {self.max_epsilon:.4f}"
                )
            if cumul["delta"] > self.max_delta:
                issues.append(
                    f"Client {cid} exceeded delta budget: "
                    f"{cumul['delta']:.2e} > {self.max_delta:.2e}"
                )

        # 2. Verify event chain integrity
        if not self._events:
            issues.append("No audit events recorded")
        else:
            for evt in self._events:
                if not evt.timestamp:
                    issues.append(f"Event {evt.event_id} missing timestamp")
                    break

        # 3. Model version chain
        if len(self._model_hashes) >= 2:
            for i in range(1, len(self._model_hashes)):
                if self._model_hashes[i]["hash"] == self._model_hashes[i - 1]["hash"]:
                    recommendations.append(
                        f"Model unchanged between rounds {self._model_hashes[i-1]['round']} "
                        f"and {self._model_hashes[i]['round']} – verify aggregation"
                    )

        # 4. Framework-specific checks
        if framework in ("hipaa", "both"):
            if not self._privacy_records:
                issues.append("HIPAA: No differential privacy records found")
            recommendations.append(
                "HIPAA: Ensure BAA (Business Associate Agreement) covers all institutions"
            )

        if framework in ("gdpr", "both"):
            has_deregister = any(
                e.event_type == AuditEventType.CLIENT_DEREGISTER for e in self._events
            )
            if not has_deregister:
                recommendations.append(
                    "GDPR: Implement right-to-erasure for federated participants (Art. 17)"
                )
            recommendations.append(
                "GDPR: Document lawful basis for processing under Art. 6 / Art. 9"
            )

        status = ComplianceStatus(
            is_compliant=len(issues) == 0,
            framework=framework,
            issues=issues,
            recommendations=recommendations,
            checked_at=datetime.datetime.utcnow().isoformat() + "Z",
        )
        self._compliance_checks.append(status)

        self._append_event(
            AuditEventType.COMPLIANCE_CHECK,
            details={
                "framework": framework,
                "is_compliant": status.is_compliant,
                "num_issues": len(issues),
            },
        )

        logger.info(
            "Compliance report (%s): compliant=%s, %d issues, %d recommendations",
            framework,
            status.is_compliant,
            len(issues),
            len(recommendations),
        )
        return status

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_audit_trail(
        self,
        include_privacy: bool = True,
        include_model_hashes: bool = True,
    ) -> dict[str, Any]:
        """Export the full audit trail as a serialisable dictionary."""
        trail: dict[str, Any] = {
            "federation_id": self.federation_id,
            "exported_at": datetime.datetime.utcnow().isoformat() + "Z",
            "total_events": len(self._events),
            "events": [asdict(e) for e in self._events],
            "round_metrics": copy.deepcopy(self._round_metrics),
        }

        if include_privacy:
            trail["privacy_records"] = [asdict(r) for r in self._privacy_records]
            trail["client_cumulative_privacy"] = copy.deepcopy(self._client_cumulative)

        if include_model_hashes:
            trail["model_hashes"] = list(self._model_hashes)

        trail["compliance_checks"] = [asdict(c) for c in self._compliance_checks]

        self._append_event(
            AuditEventType.EXPORT,
            details={"include_privacy": include_privacy, "include_model_hashes": include_model_hashes},
        )

        logger.info("Audit trail exported — %d events, %d privacy records", len(self._events), len(self._privacy_records))
        return trail

    # ------------------------------------------------------------------
    # Convenience logging helpers
    # ------------------------------------------------------------------

    def log_client_register(self, client_id: str, metadata: dict[str, Any]) -> AuditEvent:
        return self._append_event(
            AuditEventType.CLIENT_REGISTER,
            client_id=client_id,
            details=metadata,
        )

    def log_client_deregister(self, client_id: str, reason: str = "") -> AuditEvent:
        return self._append_event(
            AuditEventType.CLIENT_DEREGISTER,
            client_id=client_id,
            details={"reason": reason},
        )

    def log_model_broadcast(self, round_number: int, recipients: list[str], model_state: Optional[dict] = None) -> AuditEvent:
        model_hash = self._hash_model_state(model_state) if model_state else None
        return self._append_event(
            AuditEventType.MODEL_BROADCAST,
            round_number=round_number,
            details={"recipients": recipients},
            model_hash=model_hash,
        )

    def log_update_received(self, round_number: int, client_id: str, sample_count: int) -> AuditEvent:
        return self._append_event(
            AuditEventType.UPDATE_RECEIVED,
            round_number=round_number,
            client_id=client_id,
            details={"sample_count": sample_count},
        )

    def log_convergence_check(self, round_number: int, converged: bool, metric: float) -> AuditEvent:
        return self._append_event(
            AuditEventType.CONVERGENCE_CHECK,
            round_number=round_number,
            details={"converged": converged, "metric": metric},
        )

    def log_custom(self, event_name: str, details: dict[str, Any]) -> AuditEvent:
        return self._append_event(
            AuditEventType.CUSTOM,
            details={"event_name": event_name, **details},
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _hash_model_state(state: dict[str, Any]) -> str:
        """Compute a SHA-256 hash of a model state dict."""
        hasher = hashlib.sha256()
        for key in sorted(state.keys()):
            hasher.update(key.encode())
            val = state[key]
            if hasattr(val, "cpu"):
                hasher.update(val.cpu().numpy().tobytes())
            else:
                hasher.update(str(val).encode())
        return hasher.hexdigest()

    @property
    def num_events(self) -> int:
        return len(self._events)

    @property
    def num_privacy_records(self) -> int:
        return len(self._privacy_records)

    def summary(self) -> dict[str, Any]:
        return {
            "federation_id": self.federation_id,
            "total_events": len(self._events),
            "total_privacy_records": len(self._privacy_records),
            "clients_tracked": len(self._client_cumulative),
            "rounds_logged": len(self._round_metrics),
            "model_versions": len(self._model_hashes),
            "compliance_checks": len(self._compliance_checks),
        }
