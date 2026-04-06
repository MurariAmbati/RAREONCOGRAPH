"""
WebSocket route handlers for RareOncoGraph.

Provides real-time streaming for:
- Analysis progress updates
- Graph mutation notifications
- Live evidence feed
- Case status changes

All messages use a JSON protocol with a ``type`` field discriminator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from rareoncograph.api.auth import validate_api_key
from rareoncograph.api.websocket.manager import ConnectedClient, ConnectionManager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])


# ── Helpers ─────────────────────────────────────────────────────────────────

def _get_manager() -> ConnectionManager:
    """Retrieve the WebSocket manager from the registry."""
    try:
        from rareoncograph.api.dependencies import get_registry

        reg = get_registry()
        if reg.websocket_manager is not None:
            return reg.websocket_manager
    except Exception:
        pass
    # Fallback singleton for standalone usage
    return ConnectionManager()


def _validate_ws_token(token: str | None) -> bool:
    """Validate the API key provided as query param for WS auth.

    WebSocket cannot use normal header-based auth from browsers,
    so we accept the key via query string.
    """
    if token is None:
        return False
    try:
        validate_api_key(token)
        return True
    except Exception:
        return False


# ═════════════════════════════════════════════════════════════════════════════
# Main WebSocket endpoint
# ═════════════════════════════════════════════════════════════════════════════

@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    token: str | None = Query(default=None),
) -> None:
    """Primary WebSocket endpoint.

    Query param ``token`` carries the API key for authentication.

    **Inbound message types:**

    - ``{"type": "join", "room": "<room>"}`` — subscribe to a room
    - ``{"type": "leave", "room": "<room>"}`` — unsubscribe
    - ``{"type": "ping"}`` — keep-alive
    - ``{"type": "subscribe_analysis", "case_id": "..."}`` — shorthand
    - ``{"type": "subscribe_evidence", "gene": "..."}`` — live evidence
    - ``{"type": "subscribe_graph"}`` — graph mutation feed

    **Outbound message types:**

    - ``{"type": "connected", "client_id": "..."}``
    - ``{"type": "joined", "room": "..."}``
    - ``{"type": "left", "room": "..."}``
    - ``{"type": "analysis_progress", ...}``
    - ``{"type": "evidence_update", ...}``
    - ``{"type": "graph_update", ...}``
    - ``{"type": "case_status", ...}``
    - ``{"type": "heartbeat", "ts": ...}``
    - ``{"type": "error", "detail": "..."}``
    """
    # Auth check
    if not _validate_ws_token(token):
        await websocket.close(code=4001, reason="Invalid or missing API key")
        return

    manager = _get_manager()
    client = await manager.connect(websocket)

    try:
        await _receive_loop(client, manager)
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WS error for client %s", client.client_id)
    finally:
        await manager.disconnect(client.client_id)


async def _receive_loop(client: ConnectedClient, manager: ConnectionManager) -> None:
    """Process inbound messages with domain-specific handling."""
    while True:
        raw = await client.websocket.receive_text()
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            await client.send_json({"type": "error", "detail": "Invalid JSON"})
            continue

        msg_type = data.get("type", "")

        # ── Room operations ─────────────────────────────────
        if msg_type == "join":
            room = data.get("room", "")
            if room:
                manager.join_room(client.client_id, room)
                await client.send_json({"type": "joined", "room": room})
            else:
                await client.send_json({"type": "error", "detail": "Missing room"})

        elif msg_type == "leave":
            room = data.get("room", "")
            if room:
                manager.leave_room(client.client_id, room)
                await client.send_json({"type": "left", "room": room})

        # ── Keep-alive ──────────────────────────────────────
        elif msg_type == "ping":
            await client.send_json({"type": "pong", "ts": int(time.monotonic())})

        # ── Analysis subscription shorthand ─────────────────
        elif msg_type == "subscribe_analysis":
            case_id = data.get("case_id", "")
            if not case_id:
                await client.send_json({"type": "error", "detail": "Missing case_id"})
                continue
            room = f"case:{case_id}"
            manager.join_room(client.client_id, room)
            await client.send_json(
                {"type": "subscribed", "channel": "analysis", "case_id": case_id, "room": room}
            )
            # Send initial status
            status_data = _get_case_status(case_id)
            if status_data:
                await client.send_json(
                    {"type": "case_status", "case_id": case_id, **status_data}
                )

        # ── Evidence feed ───────────────────────────────────
        elif msg_type == "subscribe_evidence":
            gene = data.get("gene", "")
            room = f"evidence:{gene}" if gene else "evidence:all"
            manager.join_room(client.client_id, room)
            await client.send_json(
                {"type": "subscribed", "channel": "evidence", "room": room}
            )

        # ── Graph updates ───────────────────────────────────
        elif msg_type == "subscribe_graph":
            manager.join_room(client.client_id, "graph:updates")
            await client.send_json(
                {"type": "subscribed", "channel": "graph", "room": "graph:updates"}
            )

        # ── Unsubscribe shorthands ──────────────────────────
        elif msg_type == "unsubscribe_analysis":
            case_id = data.get("case_id", "")
            room = f"case:{case_id}"
            manager.leave_room(client.client_id, room)
            await client.send_json({"type": "unsubscribed", "room": room})

        elif msg_type == "unsubscribe_evidence":
            gene = data.get("gene", "")
            room = f"evidence:{gene}" if gene else "evidence:all"
            manager.leave_room(client.client_id, room)
            await client.send_json({"type": "unsubscribed", "room": room})

        elif msg_type == "unsubscribe_graph":
            manager.leave_room(client.client_id, "graph:updates")
            await client.send_json({"type": "unsubscribed", "room": "graph:updates"})

        # ── Status query ────────────────────────────────────
        elif msg_type == "get_status":
            await client.send_json(
                {
                    "type": "status",
                    "active_connections": manager.active_connections,
                    "rooms": manager.active_rooms,
                    "your_rooms": list(client.rooms),
                }
            )

        else:
            await client.send_json(
                {"type": "ack", "received_type": msg_type}
            )


# ── Notification helpers (called by background tasks) ──────────────────────

def _get_case_status(case_id: str) -> dict[str, Any] | None:
    """Pull current case status from the in-process store."""
    try:
        from rareoncograph.api.routes.cases import _analysis_tasks, _cases
        from uuid import UUID

        uid = UUID(case_id)
        case = _cases.get(uid)
        if case is None:
            return None
        task = _analysis_tasks.get(uid, {})
        return {
            "status": task.get("status", case.get("status", "unknown")),
            "progress": task.get("progress", 0.0),
            "current_step": task.get("current_step"),
        }
    except Exception:
        return None


async def notify_analysis_progress(
    case_id: str,
    step: str,
    progress: float,
    manager: ConnectionManager | None = None,
) -> None:
    """Broadcast analysis progress to subscribers."""
    mgr = manager or _get_manager()
    await mgr.broadcast_to_room(
        f"case:{case_id}",
        {
            "type": "analysis_progress",
            "case_id": case_id,
            "step": step,
            "progress": progress,
            "ts": int(time.monotonic()),
        },
    )


async def notify_case_status(
    case_id: str,
    task_status: str,
    manager: ConnectionManager | None = None,
) -> None:
    """Broadcast case status change."""
    mgr = manager or _get_manager()
    await mgr.broadcast_to_room(
        f"case:{case_id}",
        {
            "type": "case_status",
            "case_id": case_id,
            "status": task_status,
            "ts": int(time.monotonic()),
        },
    )


async def notify_evidence_update(
    gene: str,
    variant: str | None,
    update_type: str,
    details: dict[str, Any] | None = None,
    manager: ConnectionManager | None = None,
) -> None:
    """Broadcast evidence update to gene-specific and global subscribers."""
    mgr = manager or _get_manager()
    message = {
        "type": "evidence_update",
        "gene": gene,
        "variant": variant,
        "update_type": update_type,
        "details": details or {},
        "ts": int(time.monotonic()),
    }
    # Gene-specific room
    await mgr.broadcast_to_room(f"evidence:{gene}", message)
    # Global evidence room
    await mgr.broadcast_to_room("evidence:all", message)


async def notify_graph_update(
    operation: str,
    node_ids: list[str] | None = None,
    edge_ids: list[str] | None = None,
    details: dict[str, Any] | None = None,
    manager: ConnectionManager | None = None,
) -> None:
    """Broadcast graph mutation to subscribers."""
    mgr = manager or _get_manager()
    await mgr.broadcast_to_room(
        "graph:updates",
        {
            "type": "graph_update",
            "operation": operation,
            "node_ids": node_ids or [],
            "edge_ids": edge_ids or [],
            "details": details or {},
            "ts": int(time.monotonic()),
        },
    )
