"""
RareOncoGraph API Layer.

FastAPI-based REST API and WebSocket interface for the RareOncoGraph
rare-cancer knowledge graph reasoning engine.
"""

from rareoncograph.api.app import create_app

__all__ = ["create_app"]
