"""
FewShotPipeline — few-shot adaptation for rare cancers with minimal examples.

Steps:
1. load_pretrained   — Load the base pretrained model
2. create_episodes   — Build N-way K-shot episode batches
3. train_adapter     — Train a lightweight adapter (ProtoNet / MAML-style)
4. evaluate          — Evaluate on held-out query sets
5. save_adapted_model — Persist the adapted model
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class FewShotPipeline(BasePipeline):
    """Few-shot adaptation for ultra-rare cancers with < 10 examples."""

    def __init__(
        self,
        *,
        pretrained_path: str | Path = "models/pretrained/pretrained_checkpoint.pt",
        n_way: int = 5,
        k_shot: int = 3,
        n_query: int = 10,
        n_episodes: int = 200,
        adapter_dim: int = 64,
        learning_rate: float = 1e-3,
        model_dir: str | Path = "models/few_shot",
        checkpoint_dir: str | None = "checkpoints/few_shot",
        **kw: Any,
    ) -> None:
        self._pretrained_path = Path(pretrained_path)
        self._n_way = n_way
        self._k_shot = k_shot
        self._n_query = n_query
        self._n_episodes = n_episodes
        self._adapter_dim = adapter_dim
        self._lr = learning_rate
        self._model_dir = Path(model_dir)
        self._model_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(name="few_shot_adaptation", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("load_pretrained", self._load_pretrained)
        self.add_step("create_episodes", self._create_episodes, depends_on=["load_pretrained"])
        self.add_step("train_adapter", self._train_adapter, depends_on=["create_episodes"])
        self.add_step("evaluate", self._evaluate, depends_on=["train_adapter"])
        self.add_step("save_adapted_model", self._save_adapted_model, depends_on=["evaluate"])

    # ------------------------------------------------------------------

    async def _load_pretrained(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Load pretrained encoder."""
        import torch

        if self._pretrained_path.exists():
            ckpt = torch.load(self._pretrained_path, map_location="cpu", weights_only=False)
            hidden_dim = ckpt.get("hidden_dim", 128)
            ctx["pretrained_checkpoint"] = ckpt
            logger.info("Loaded pretrained model (dim=%d)", hidden_dim)
        else:
            hidden_dim = 128
            ctx["pretrained_checkpoint"] = {"hidden_dim": hidden_dim}
            logger.warning("No pretrained model found — using random init")

        ctx["hidden_dim"] = hidden_dim
        return {"hidden_dim": hidden_dim}

    async def _create_episodes(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Create N-way K-shot episodes from synthetic class data."""
        import torch

        rng = np.random.RandomState(42)
        hidden_dim = ctx["hidden_dim"]

        n_classes = max(self._n_way * 3, 20)
        samples_per_class = self._k_shot + self._n_query + 5

        # generate class prototypes and instances
        class_data: dict[int, np.ndarray] = {}
        for c in range(n_classes):
            prototype = rng.randn(hidden_dim) * 0.5
            samples = prototype + rng.randn(samples_per_class, hidden_dim) * 0.2
            class_data[c] = samples

        episodes: list[dict[str, Any]] = []
        for ep in range(self._n_episodes):
            chosen = rng.choice(n_classes, size=self._n_way, replace=False)
            support_x: list[np.ndarray] = []
            support_y: list[int] = []
            query_x: list[np.ndarray] = []
            query_y: list[int] = []

            for label, cls_id in enumerate(chosen):
                data = class_data[cls_id]
                perm = rng.permutation(len(data))
                s_idx = perm[: self._k_shot]
                q_idx = perm[self._k_shot : self._k_shot + self._n_query]

                support_x.extend(data[s_idx])
                support_y.extend([label] * self._k_shot)
                query_x.extend(data[q_idx])
                query_y.extend([label] * len(q_idx))

            episodes.append({
                "support_x": torch.tensor(np.array(support_x), dtype=torch.float32),
                "support_y": torch.tensor(support_y, dtype=torch.long),
                "query_x": torch.tensor(np.array(query_x), dtype=torch.float32),
                "query_y": torch.tensor(query_y, dtype=torch.long),
            })

        ctx["episodes"] = episodes
        logger.info("Created %d episodes (%d-way %d-shot)", len(episodes), self._n_way, self._k_shot)
        return {"n_episodes": len(episodes)}

    async def _train_adapter(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Train a Prototypical Network adapter on episodes."""
        import torch
        import torch.nn as nn

        hidden_dim = ctx["hidden_dim"]
        episodes = ctx["episodes"]

        # Adapter: lightweight projection
        adapter = nn.Sequential(
            nn.Linear(hidden_dim, self._adapter_dim),
            nn.ReLU(),
            nn.Linear(self._adapter_dim, self._adapter_dim),
        )
        optimizer = torch.optim.Adam(adapter.parameters(), lr=self._lr)

        losses: list[float] = []
        accuracies: list[float] = []

        for ep_idx, ep in enumerate(episodes):
            sx, sy = ep["support_x"], ep["support_y"]
            qx, qy = ep["query_x"], ep["query_y"]

            # embed
            s_emb = adapter(sx)
            q_emb = adapter(qx)

            # compute prototypes per class
            n_classes = sy.max().item() + 1
            prototypes = torch.zeros(n_classes, self._adapter_dim)
            for c in range(n_classes):
                mask = sy == c
                if mask.any():
                    prototypes[c] = s_emb[mask].mean(dim=0)

            # distances to prototypes (negative Euclidean -> logits)
            dists = torch.cdist(q_emb, prototypes)
            logits = -dists

            loss = nn.functional.cross_entropy(logits, qy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pred = logits.argmax(dim=1)
            acc = (pred == qy).float().mean().item()
            losses.append(loss.item())
            accuracies.append(acc)

            if (ep_idx + 1) % 50 == 0:
                recent_acc = float(np.mean(accuracies[-50:]))
                logger.info("Episode %d/%d — acc: %.4f, loss: %.4f",
                            ep_idx + 1, len(episodes), recent_acc, float(np.mean(losses[-50:])))

        ctx["adapter"] = adapter
        ctx["train_losses"] = losses
        ctx["train_accuracies"] = accuracies

        final_acc = float(np.mean(accuracies[-20:]))
        logger.info("Adapter training complete — final acc: %.4f", final_acc)
        return {"final_train_acc": round(final_acc, 4), "mean_loss": round(float(np.mean(losses)), 6)}

    async def _evaluate(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Evaluate adapter on held-out episodes."""
        import torch

        adapter = ctx["adapter"]
        hidden_dim = ctx["hidden_dim"]
        rng = np.random.RandomState(999)

        # generate 50 test episodes
        n_classes = max(self._n_way * 3, 20)
        samples_per_class = self._k_shot + self._n_query + 5
        class_data: dict[int, np.ndarray] = {}
        for c in range(n_classes):
            prototype = rng.randn(hidden_dim) * 0.5
            class_data[c] = prototype + rng.randn(samples_per_class, hidden_dim) * 0.2

        accs: list[float] = []
        adapter.eval()
        with torch.no_grad():
            for _ in range(50):
                chosen = rng.choice(n_classes, size=self._n_way, replace=False)
                support_x, support_y, query_x, query_y = [], [], [], []
                for label, cls_id in enumerate(chosen):
                    data = class_data[cls_id]
                    perm = rng.permutation(len(data))
                    support_x.extend(data[perm[: self._k_shot]])
                    support_y.extend([label] * self._k_shot)
                    query_x.extend(data[perm[self._k_shot : self._k_shot + self._n_query]])
                    query_y.extend([label] * self._n_query)

                sx = adapter(torch.tensor(np.array(support_x), dtype=torch.float32))
                qx = adapter(torch.tensor(np.array(query_x), dtype=torch.float32))
                sy = torch.tensor(support_y, dtype=torch.long)
                qy = torch.tensor(query_y, dtype=torch.long)

                protos = torch.zeros(self._n_way, self._adapter_dim)
                for c in range(self._n_way):
                    protos[c] = sx[sy == c].mean(dim=0)

                logits = -torch.cdist(qx, protos)
                pred = logits.argmax(dim=1)
                accs.append((pred == qy).float().mean().item())

        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))
        ci95 = 1.96 * std_acc / np.sqrt(len(accs))

        metrics = {
            "mean_accuracy": round(mean_acc, 4),
            "std": round(std_acc, 4),
            "ci_95": round(float(ci95), 4),
            "n_episodes": 50,
        }
        ctx["eval_metrics"] = metrics
        logger.info("Few-shot eval: acc=%.4f ± %.4f (95%% CI)", mean_acc, ci95)
        return metrics

    async def _save_adapted_model(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Persist the adapted model."""
        import torch

        adapter = ctx["adapter"]
        metrics = ctx.get("eval_metrics", {})
        path = self._model_dir / f"few_shot_{self._n_way}way_{self._k_shot}shot.pt"
        torch.save({
            "adapter_state_dict": adapter.state_dict(),
            "n_way": self._n_way,
            "k_shot": self._k_shot,
            "adapter_dim": self._adapter_dim,
            "metrics": metrics,
        }, path)
        logger.info("Saved few-shot model to %s", path)
        return {"model_path": str(path)}
