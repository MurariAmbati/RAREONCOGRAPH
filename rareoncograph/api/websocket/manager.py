"""
WebSocket connection manager for RareOncoGraph.

Supports:
- Connection tracking with unique client IDs
- Room/channel subscriptions (e.g. ``case:<uuid>``)
- Broadcast to all connections or to a specific room
- Per-connection message queues for back-pressure
- Heartbeat / keep-alive with configurable interval
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

logger = logging.getLogger(__name__)

# ── Configuration ───────────────────────────────────────────────────────────

DEFAULT_HEARTBEAT_INTERVAL = 30.0  # seconds
MAX_QUEUE_SIZE = 256


# ── Client wrapper ──────────────────────────────────────────────────────────

@dataclass
class ConnectedClient:
    """State for a single WebSocket connection."""

    client_id: str
    websocket: WebSocket
    rooms: set[str] = field(default_factory=set)
    queue: asyncio.Queue[dict[str, Any]] = field(default_factory=lambda: asyncio.Queue(maxsize=MAX_QUEUE_SIZE))
    connected_at: float = field(default_factory=time.monotonic)
    last_heartbeat: float = field(default_factory=time.monotonic)
    _send_task: asyncio.Task[None] | None = field(default=None, repr=False)

    @property
    def is_connected(self) -> bool:
        return self.websocket.client_state == WebSocketState.CONNECTED

    async def send_json(self, data: dict[str, Any]) -> None:
        """Best-effort send; drop if queue full."""
        try:
            self.queue.put_nowait(data)
        except asyncio.QueueFull:
            logger.warning("Dropping message for client %s — queue full", self.client_id)


# ═════════════════════════════════════════════════════════════════════════════
# Connection Manager
# ═════════════════════════════════════════════════════════════════════════════

class ConnectionManager:
    """Central WebSocket connection and room manager."""

    def __init__(self, heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL) -> None:
        self._clients: dict[str, ConnectedClient] = {}
        self._rooms: dict[str, set[str]] = defaultdict(set)  # room -> {client_id}
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_task: asyncio.Task[None] | None = None

    # ── Lifecycle ───────────────────────────────────────────────────────

    async def connect(self, websocket: WebSocket) -> ConnectedClient:
        """Accept a WebSocket and register the client."""
        await websocket.accept()
        client_id = uuid.uuid4().hex
        client = ConnectedClient(client_id=client_id, websocket=websocket)

        # Start per-client drain loop
        client._send_task = asyncio.create_task(self._drain_queue(client))

        self._clients[client_id] = client
        logger.info("WS connected: %s (total=%d)", client_id, len(self._clients))

        # Ensure heartbeat loop is running
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        # Notify client of its ID
        await client.send_json({"type": "connected", "client_id": client_id})
        return client

    async def disconnect(self, client_id: str) -> None:
        """Unregister a client and clean up rooms."""
        client = self._clients.pop(client_id, None)
        if client is None:
            return

        # Cancel drain task
        if client._send_task and not client._send_task.done():
            client._send_task.cancel()

        # Remove from all rooms
        for room in list(client.rooms):
            self._rooms[room].discard(client_id)
            if not self._rooms[room]:
                del self._rooms[room]

        logger.info("WS disconnected: %s (total=%d)", client_id, len(self._clients))

    # ── Room management ─────────────────────────────────────────────────

    def join_room(self, client_id: str, room: str) -> bool:
        client = self._clients.get(client_id)
        if client is None:
            return False
        client.rooms.add(room)
        self._rooms[room].add(client_id)
        logger.debug("Client %s joined room %s", client_id, room)
        return True

    def leave_room(self, client_id: str, room: str) -> bool:
        client = self._clients.get(client_id)
        if client is None:
            return False
        client.rooms.discard(room)
        self._rooms[room].discard(client_id)
        if not self._rooms[room]:
            del self._rooms[room]
        logger.debug("Client %s left room %s", client_id, room)
        return True

    def get_room_members(self, room: str) -> list[str]:
        return list(self._rooms.get(room, set()))

    # ── Broadcasting ────────────────────────────────────────────────────

    async def broadcast(self, message: dict[str, Any]) -> int:
        """Send a message to **all** connected clients."""
        sent = 0
        for client in list(self._clients.values()):
            if client.is_connected:
                await client.send_json(message)
                sent += 1
        return sent

    async def broadcast_to_room(self, room: str, message: dict[str, Any]) -> int:
        """Send a message to all clients in *room*."""
        member_ids = self._rooms.get(room, set())
        sent = 0
        for cid in list(member_ids):
            client = self._clients.get(cid)
            if client and client.is_connected:
                await client.send_json(message)
                sent += 1
        return sent

    async def send_to_client(self, client_id: str, message: dict[str, Any]) -> bool:
        """Send a message to a specific client."""
        client = self._clients.get(client_id)
        if client is None or not client.is_connected:
            return False
        await client.send_json(message)
        return True

    # ── Statistics ──────────────────────────────────────────────────────

    @property
    def active_connections(self) -> int:
        return len(self._clients)

    @property
    def active_rooms(self) -> dict[str, int]:
        return {room: len(members) for room, members in self._rooms.items()}

    def get_client_info(self, client_id: str) -> dict[str, Any] | None:
        client = self._clients.get(client_id)
        if client is None:
            return None
        return {
            "client_id": client.client_id,
            "rooms": list(client.rooms),
            "connected_at": client.connected_at,
            "queue_size": client.queue.qsize(),
        }

    # ── Internal loops ──────────────────────────────────────────────────

    async def _drain_queue(self, client: ConnectedClient) -> None:
        """Continuously drain the per-client message queue."""
        try:
            while client.is_connected:
                message = await client.queue.get()
                try:
                    await client.websocket.send_json(message)
                except Exception:
                    break
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("Drain loop ended for %s", client.client_id)

    async def _heartbeat_loop(self) -> None:
        """Periodically ping all clients to detect stale connections."""
        try:
            while self._clients:
                await asyncio.sleep(self._heartbeat_interval)
                now = time.monotonic()
                stale: list[str] = []

                for cid, client in list(self._clients.items()):
                    if not client.is_connected:
                        stale.append(cid)
                        continue
                    try:
                        await client.send_json(
                            {"type": "heartbeat", "ts": int(now)}
                        )
                        client.last_heartbeat = now
                    except Exception:
                        stale.append(cid)

                for cid in stale:
                    await self.disconnect(cid)
        except asyncio.CancelledError:
            pass

    # ── Receive loop helper ─────────────────────────────────────────────

    async def receive_loop(self, client: ConnectedClient) -> None:
        """Read messages from the client until disconnect.

        This is intended to be called from a WebSocket route handler.
        The handler should instantiate the connection via ``connect()``,
        then call this method, and finally call ``disconnect()`` when
        it returns.
        """
        try:
            while True:
                raw = await client.websocket.receive_text()
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    await client.send_json(
                        {"type": "error", "detail": "Invalid JSON"}
                    )
                    continue

                msg_type = data.get("type", "")

                if msg_type == "join":
                    room = data.get("room", "")
                    if room:
                        self.join_room(client.client_id, room)
                        await client.send_json(
                            {"type": "joined", "room": room}
                        )

                elif msg_type == "leave":
                    room = data.get("room", "")
                    if room:
                        self.leave_room(client.client_id, room)
                        await client.send_json(
                            {"type": "left", "room": room}
                        )

                elif msg_type == "ping":
                    await client.send_json({"type": "pong"})

                else:
                    # Forward to subclass handler or ignore
                    await self._handle_custom_message(client, data)

        except WebSocketDisconnect:
            pass

    async def _handle_custom_message(
        self, client: ConnectedClient, data: dict[str, Any]
    ) -> None:
        """Override point for domain-specific messages."""
        await client.send_json(
            {"type": "ack", "received_type": data.get("type", "unknown")}
        )
