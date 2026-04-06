#!/usr/bin/env python3
"""
Validate that all RareOncoGraph dependencies, services, and data
are correctly installed and configured.

Runs a series of diagnostic checks and prints a colour-coded report.

Usage:
    python -m scripts.validate_installation
    python -m scripts.validate_installation --fix
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Colour helpers (ANSI) ────────────────────────────────────────────────
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

PASS = f"{GREEN}PASS{RESET}"
FAIL = f"{RED}FAIL{RESET}"
WARN = f"{YELLOW}WARN{RESET}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="validate_installation",
        description="Validate RareOncoGraph installation and service connectivity.",
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="Attempt to auto-fix common issues (create dirs, install missing packages).",
    )
    parser.add_argument(
        "--skip-services", action="store_true",
        help="Skip external service checks (Neo4j, Redis).",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print extra diagnostic detail.",
    )
    return parser.parse_args()


class CheckResult:
    """A single validation check result."""
    def __init__(self, name: str, status: str, detail: str = ""):
        self.name = name
        self.status = status  # "pass", "fail", "warn"
        self.detail = detail

    def __str__(self) -> str:
        icon = {"pass": PASS, "fail": FAIL, "warn": WARN}[self.status]
        detail = f"  {self.detail}" if self.detail else ""
        return f"  [{icon}] {self.name}{detail}"


# ═══════════════════════════════════════════════════════════════════════════
# Individual checks
# ═══════════════════════════════════════════════════════════════════════════

def check_python_version() -> CheckResult:
    v = sys.version_info
    version_str = f"{v.major}.{v.minor}.{v.micro}"
    if v >= (3, 10):
        return CheckResult("Python version", "pass", version_str)
    return CheckResult("Python version", "fail", f"{version_str} (need ≥3.10)")


def check_core_packages() -> list[CheckResult]:
    results: list[CheckResult] = []
    required = [
        ("pydantic", "pydantic"),
        ("fastapi", "fastapi"),
        ("neo4j", "neo4j"),
        ("networkx", "networkx"),
        ("torch", "torch"),
        ("torch_geometric", "torch-geometric"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("httpx", "httpx"),
        ("tqdm", "tqdm"),
        ("rich", "rich"),
        ("transformers", "transformers"),
        ("biopython", "Bio"),
        ("redis", "redis"),
        ("orjson", "orjson"),
    ]
    for display_name, import_name in required:
        try:
            mod = importlib.import_module(import_name.split(".")[0]
                                          if "." in import_name else import_name)
            ver = getattr(mod, "__version__", "installed")
            results.append(CheckResult(f"Package: {display_name}", "pass", str(ver)))
        except ImportError:
            results.append(CheckResult(f"Package: {display_name}", "fail", "not installed"))
    return results


def check_project_importable() -> list[CheckResult]:
    results: list[CheckResult] = []
    modules = [
        "rareoncograph",
        "rareoncograph.constants",
        "rareoncograph.types",
        "rareoncograph.graph_builder.builder",
        "rareoncograph.case_mapper.case_model",
        "rareoncograph.transfer.reasoner",
        "rareoncograph.api.app",
        "config.settings",
    ]
    for mod_name in modules:
        try:
            importlib.import_module(mod_name)
            results.append(CheckResult(f"Module: {mod_name}", "pass"))
        except Exception as exc:
            results.append(CheckResult(f"Module: {mod_name}", "fail", str(exc)[:80]))
    return results


def check_directories(fix: bool) -> list[CheckResult]:
    results: list[CheckResult] = []
    required_dirs = [
        Path("data"),
        Path("data/tcga"),
        Path("data/evidence"),
        Path("data/literature"),
        Path("cache"),
        Path("logs"),
        Path("exports"),
        Path("checkpoints"),
    ]
    for d in required_dirs:
        full = PROJECT_ROOT / d
        if full.is_dir():
            results.append(CheckResult(f"Dir: {d}", "pass"))
        elif fix:
            full.mkdir(parents=True, exist_ok=True)
            results.append(CheckResult(f"Dir: {d}", "pass", "created"))
        else:
            results.append(CheckResult(f"Dir: {d}", "warn", "missing (use --fix)"))
    return results


def check_env_file() -> CheckResult:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        return CheckResult(".env file", "pass")
    return CheckResult(".env file", "warn",
                       "not found (optional, will use defaults)")


def check_binary_tools() -> list[CheckResult]:
    results: list[CheckResult] = []
    tools = [
        ("docker", "Docker (container runtime)"),
        ("docker-compose", "docker-compose"),
        ("git", "Git"),
    ]
    for cmd, display in tools:
        if shutil.which(cmd):
            results.append(CheckResult(display, "pass"))
        else:
            results.append(CheckResult(display, "warn", "not found in PATH"))
    return results


async def check_neo4j() -> CheckResult:
    """Test Neo4j connectivity."""
    try:
        from config.settings import get_settings
        settings = get_settings()
        from neo4j import AsyncGraphDatabase
        driver = AsyncGraphDatabase.driver(
            settings.neo4j.uri,
            auth=(settings.neo4j.username,
                  settings.neo4j.password.get_secret_value()),
        )
        async with driver.session() as session:
            result = await session.run("RETURN 1 AS n")
            record = await result.single()
            if record and record["n"] == 1:
                await driver.close()
                return CheckResult("Neo4j connection", "pass", settings.neo4j.uri)
        await driver.close()
        return CheckResult("Neo4j connection", "fail", "unexpected response")
    except Exception as exc:
        return CheckResult("Neo4j connection", "fail", str(exc)[:80])


async def check_redis() -> CheckResult:
    """Test Redis connectivity."""
    try:
        from config.settings import get_settings
        settings = get_settings()
        import redis.asyncio as aioredis
        client = aioredis.from_url(settings.redis.url)
        pong = await client.ping()
        await client.aclose()
        if pong:
            return CheckResult("Redis connection", "pass", settings.redis.url)
        return CheckResult("Redis connection", "fail", "no pong")
    except Exception as exc:
        return CheckResult("Redis connection", "fail", str(exc)[:80])


def check_gpu() -> CheckResult:
    """Check if a GPU is available for model training."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return CheckResult("GPU (CUDA)", "pass", name)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return CheckResult("GPU (MPS)", "pass", "Apple Silicon")
        return CheckResult("GPU", "warn", "not available (CPU only)")
    except ImportError:
        return CheckResult("GPU", "warn", "torch not installed")


def check_data_files() -> list[CheckResult]:
    results: list[CheckResult] = []
    expected = [
        ("rareoncograph/benchmarks/datasets", "benchmark datasets"),
        ("rareoncograph/disease_packs/packs", "disease pack definitions"),
        ("rareoncograph/ontologies/oncotree", "OncoTree ontology"),
    ]
    for rel_path, description in expected:
        full = PROJECT_ROOT / rel_path
        if full.is_dir() and any(full.iterdir()):
            results.append(CheckResult(f"Data: {description}", "pass"))
        elif full.is_dir():
            results.append(CheckResult(f"Data: {description}", "warn", "dir exists but empty"))
        else:
            results.append(CheckResult(f"Data: {description}", "warn", "not found"))
    return results


async def run_all_checks(args: argparse.Namespace) -> list[CheckResult]:
    results: list[CheckResult] = []

    results.append(check_python_version())
    results.extend(check_core_packages())
    results.extend(check_project_importable())
    results.extend(check_directories(fix=args.fix))
    results.append(check_env_file())
    results.extend(check_binary_tools())
    results.append(check_gpu())
    results.extend(check_data_files())

    if not args.skip_services:
        results.append(await check_neo4j())
        results.append(await check_redis())

    return results


def main() -> None:
    args = _parse_args()
    results = asyncio.run(run_all_checks(args))

    print(f"\n{BOLD}{CYAN}╔══════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║    RareOncoGraph Installation Diagnostic Report  ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════╝{RESET}\n")

    n_pass = sum(1 for r in results if r.status == "pass")
    n_fail = sum(1 for r in results if r.status == "fail")
    n_warn = sum(1 for r in results if r.status == "warn")

    for r in results:
        print(str(r))

    print(f"\n{'─' * 50}")
    print(f"  Total checks: {len(results)}")
    print(f"  {GREEN}Passed{RESET}: {n_pass}   {RED}Failed{RESET}: {n_fail}   {YELLOW}Warnings{RESET}: {n_warn}")

    if n_fail == 0:
        print(f"\n  {GREEN}{BOLD}✓ Installation looks good!{RESET}")
    else:
        print(f"\n  {RED}{BOLD}✗ {n_fail} check(s) failed. Please fix before proceeding.{RESET}")

    sys.exit(1 if n_fail > 0 else 0)


if __name__ == "__main__":
    main()
