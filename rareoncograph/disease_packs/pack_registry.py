"""
Disease pack registry with auto-discovery, lazy loading, and version tracking.

The :class:`DiseasePackRegistry` is the central catalogue of all available
disease packs. It supports:

- Auto-discovery from the built-in ``packs`` sub-package.
- Registration of external / user-defined packs at runtime.
- Lazy instantiation: pack classes are imported and instantiated only on
  first access.
- Version tracking and content-hash comparison to detect stale data.
- Dependency resolution between packs that reference each other's analogs.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections import defaultdict
from typing import Any, Callable, Iterable, Optional, Type

from rareoncograph.disease_packs.base_pack import BaseDiseasePack, PackValidationResult
from rareoncograph.exceptions import (
    DiseasePackError,
    DiseasePackNotFoundError,
    DiseasePackRegistrationError,
    DiseasePackValidationError,
)

logger = logging.getLogger(__name__)


class _PackEntry:
    """Internal bookkeeping for a registered pack."""

    __slots__ = (
        "pack_class",
        "factory",
        "instance",
        "version",
        "content_hash",
        "auto_discovered",
    )

    def __init__(
        self,
        pack_class: Optional[Type[BaseDiseasePack]] = None,
        factory: Optional[Callable[[], BaseDiseasePack]] = None,
        auto_discovered: bool = False,
    ) -> None:
        self.pack_class = pack_class
        self.factory = factory
        self.instance: Optional[BaseDiseasePack] = None
        self.version: Optional[str] = None
        self.content_hash: Optional[str] = None
        self.auto_discovered = auto_discovered

    def get_or_create(self) -> BaseDiseasePack:
        """Lazily instantiate the pack."""
        if self.instance is None:
            if self.factory is not None:
                self.instance = self.factory()
            elif self.pack_class is not None:
                self.instance = self.pack_class()
            else:
                raise DiseasePackError("No class or factory to instantiate pack")
            self.version = self.instance.VERSION
            self.content_hash = self.instance.content_hash()
        return self.instance


class DiseasePackRegistry:
    """
    Central registry for disease-specific knowledge packs.

    Examples::

        registry = DiseasePackRegistry()
        registry.auto_discover()
        acc = registry.get("ACC")
        print(acc.get_known_drivers())
    """

    def __init__(self) -> None:
        self._entries: dict[str, _PackEntry] = {}
        self._aliases: dict[str, str] = {}  # alias -> canonical pack_id
        self._dependency_graph: dict[str, set[str]] = defaultdict(set)
        self._logger = logging.getLogger(f"{__name__}.DiseasePackRegistry")

    # -------------------------------------------------------------------------
    # Registration
    # -------------------------------------------------------------------------

    def register(
        self,
        pack_class: Type[BaseDiseasePack],
        *,
        aliases: Iterable[str] = (),
        overwrite: bool = False,
    ) -> None:
        """
        Register a disease pack class with the registry.

        Parameters
        ----------
        pack_class:
            A concrete subclass of :class:`BaseDiseasePack`.
        aliases:
            Additional identifiers that resolve to this pack (e.g., disease
            name, oncotree code).
        overwrite:
            If *True*, silently replace an existing registration.
        """
        pack_id = pack_class.PACK_ID
        if not pack_id:
            raise DiseasePackRegistrationError(
                f"Cannot register {pack_class.__name__}: PACK_ID is empty"
            )

        if pack_id in self._entries and not overwrite:
            raise DiseasePackRegistrationError(
                f"Pack '{pack_id}' already registered. Use overwrite=True "
                f"to replace."
            )

        self._entries[pack_id] = _PackEntry(pack_class=pack_class)
        self._logger.info("Registered pack %s (%s)", pack_id, pack_class.__name__)

        # Register aliases
        for alias in aliases:
            normalized = alias.strip().upper()
            self._aliases[normalized] = pack_id

        # Always alias oncotree code and disease name
        if pack_class.ONCOTREE_CODE:
            self._aliases[pack_class.ONCOTREE_CODE.upper()] = pack_id
        if pack_class.DISEASE_NAME:
            self._aliases[pack_class.DISEASE_NAME.upper()] = pack_id

    def register_factory(
        self,
        pack_id: str,
        factory: Callable[[], BaseDiseasePack],
        *,
        aliases: Iterable[str] = (),
        overwrite: bool = False,
    ) -> None:
        """Register a factory function that lazily creates a pack instance."""
        if pack_id in self._entries and not overwrite:
            raise DiseasePackRegistrationError(
                f"Pack '{pack_id}' already registered."
            )
        self._entries[pack_id] = _PackEntry(factory=factory)
        for alias in aliases:
            self._aliases[alias.strip().upper()] = pack_id
        self._logger.info("Registered factory for pack %s", pack_id)

    def unregister(self, pack_id: str) -> None:
        """Remove a pack and its aliases from the registry."""
        if pack_id in self._entries:
            del self._entries[pack_id]
            self._aliases = {
                k: v for k, v in self._aliases.items() if v != pack_id
            }
            self._dependency_graph.pop(pack_id, None)
            self._logger.info("Unregistered pack %s", pack_id)

    # -------------------------------------------------------------------------
    # Auto-discovery
    # -------------------------------------------------------------------------

    def auto_discover(self, package_name: str = "rareoncograph.disease_packs.packs") -> int:
        """
        Discover and register all pack classes in the given package.

        Iterates over all modules in ```package_name``, imports them, and
        registers any class that is a concrete subclass of
        :class:`BaseDiseasePack` with a non-empty ``PACK_ID``.

        Returns the number of packs discovered.
        """
        count = 0
        try:
            package = importlib.import_module(package_name)
        except ImportError as exc:
            self._logger.warning("Cannot import %s: %s", package_name, exc)
            return 0

        package_path = getattr(package, "__path__", None)
        if package_path is None:
            return 0

        for importer, modname, ispkg in pkgutil.iter_modules(package_path):
            full_name = f"{package_name}.{modname}"
            try:
                module = importlib.import_module(full_name)
            except Exception as exc:
                self._logger.warning("Failed to import %s: %s", full_name, exc)
                continue

            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BaseDiseasePack)
                    and attr is not BaseDiseasePack
                    and getattr(attr, "PACK_ID", "")
                ):
                    try:
                        self.register(attr, overwrite=True)
                        entry = self._entries[attr.PACK_ID]
                        entry.auto_discovered = True
                        count += 1
                    except DiseasePackRegistrationError as exc:
                        self._logger.warning("Skipping %s: %s", attr_name, exc)

        self._logger.info("Auto-discovered %d disease packs", count)
        return count

    # -------------------------------------------------------------------------
    # Retrieval
    # -------------------------------------------------------------------------

    def _resolve_id(self, key: str) -> str:
        """Resolve aliases and normalize casing."""
        normalized = key.strip().upper()
        if normalized in self._aliases:
            return self._aliases[normalized]
        # Try exact match on pack_id (case-insensitive)
        for pid in self._entries:
            if pid.upper() == normalized:
                return pid
        return key  # Return as-is; caller handles not-found

    def get(self, pack_id: str) -> BaseDiseasePack:
        """
        Retrieve a disease pack by ID or alias, lazily instantiating it.

        Raises :class:`DiseasePackNotFoundError` if no matching pack exists.
        """
        resolved = self._resolve_id(pack_id)
        entry = self._entries.get(resolved)
        if entry is None:
            raise DiseasePackNotFoundError(pack_id)
        return entry.get_or_create()

    def get_optional(self, pack_id: str) -> Optional[BaseDiseasePack]:
        """Return a pack or *None* if not registered."""
        try:
            return self.get(pack_id)
        except DiseasePackNotFoundError:
            return None

    def has(self, pack_id: str) -> bool:
        """Check if a pack (or alias) is registered."""
        resolved = self._resolve_id(pack_id)
        return resolved in self._entries

    # -------------------------------------------------------------------------
    # Version tracking
    # -------------------------------------------------------------------------

    def get_version_info(self, pack_id: str) -> dict[str, Optional[str]]:
        """Return version and content hash for a pack."""
        resolved = self._resolve_id(pack_id)
        entry = self._entries.get(resolved)
        if entry is None:
            raise DiseasePackNotFoundError(pack_id)
        pack = entry.get_or_create()
        return {
            "pack_id": resolved,
            "version": pack.VERSION,
            "content_hash": pack.content_hash(),
        }

    def has_changed(self, pack_id: str, known_hash: str) -> bool:
        """Check whether a pack's content hash differs from *known_hash*."""
        info = self.get_version_info(pack_id)
        return info["content_hash"] != known_hash

    # -------------------------------------------------------------------------
    # Dependency resolution
    # -------------------------------------------------------------------------

    def build_dependency_graph(self) -> dict[str, set[str]]:
        """
        Build a dependency graph between packs based on their analogs.

        If pack A lists pack B's disease as an analog, that creates a
        dependency edge A → B.
        """
        self._dependency_graph.clear()
        pack_disease_names: dict[str, str] = {}

        for pid in self._entries:
            pack = self.get(pid)
            pack_disease_names[pack.DISEASE_NAME.upper()] = pid

        for pid in self._entries:
            pack = self.get(pid)
            for analog in pack.get_known_analogs():
                dep_name = analog.disease_name.upper()
                dep_id = pack_disease_names.get(dep_name)
                if dep_id and dep_id != pid:
                    self._dependency_graph[pid].add(dep_id)

        return dict(self._dependency_graph)

    def resolve_load_order(self) -> list[str]:
        """
        Return a topological order for loading packs respecting dependencies.

        Packs with no dependencies come first. Cycles are broken arbitrarily
        to always return a valid ordering.
        """
        dep_graph = self.build_dependency_graph()
        in_degree: dict[str, int] = {pid: 0 for pid in self._entries}
        for pid, deps in dep_graph.items():
            for dep in deps:
                if dep in in_degree:
                    in_degree[dep] = in_degree.get(dep, 0)

        for pid, deps in dep_graph.items():
            for dep in deps:
                if dep in in_degree:
                    in_degree[dep] += 1

        queue: list[str] = [pid for pid, deg in in_degree.items() if deg == 0]
        order: list[str] = []
        visited: set[str] = set()

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            order.append(current)
            for dep in dep_graph.get(current, set()):
                if dep in in_degree:
                    in_degree[dep] -= 1
                    if in_degree[dep] <= 0 and dep not in visited:
                        queue.append(dep)

        # Append any remaining packs (handles cycles)
        for pid in self._entries:
            if pid not in visited:
                order.append(pid)

        return order

    # -------------------------------------------------------------------------
    # Bulk operations
    # -------------------------------------------------------------------------

    def validate_all(self) -> dict[str, PackValidationResult]:
        """Validate every registered pack and return results keyed by pack_id."""
        results: dict[str, PackValidationResult] = {}
        for pid in self._entries:
            try:
                pack = self.get(pid)
                results[pid] = pack.validate_data()
            except Exception as exc:
                results[pid] = PackValidationResult(
                    is_valid=False,
                    errors=[f"Failed to instantiate: {exc}"],
                )
        return results

    def list_packs(self) -> list[dict[str, Any]]:
        """Return a summary list of all registered packs."""
        summaries = []
        for pid, entry in sorted(self._entries.items()):
            info: dict[str, Any] = {"pack_id": pid}
            if entry.instance is not None:
                info.update(entry.instance.summary())
            elif entry.pack_class is not None:
                info["disease_name"] = entry.pack_class.DISEASE_NAME
                info["oncotree_code"] = entry.pack_class.ONCOTREE_CODE
                info["version"] = entry.pack_class.VERSION
                info["loaded"] = False
            summaries.append(info)
        return summaries

    @property
    def pack_ids(self) -> list[str]:
        """Sorted list of all registered pack IDs."""
        return sorted(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return self.has(key)

    def __iter__(self):
        for pid in sorted(self._entries):
            yield self.get(pid)

    def __repr__(self) -> str:
        return f"<DiseasePackRegistry n_packs={len(self._entries)}>"
