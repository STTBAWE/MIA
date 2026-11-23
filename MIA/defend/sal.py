"""SAL社交关系隐私防御的目标推荐器训练实现。

SAL先训练一个社交关系判别器区分真实边和非边，再更新推荐器，使判别器对两类用户对
输出概率的均值与方差更接近，推荐BPR与SAL分布损失联合优化。
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data.bundle import DatasetBundle, EmbeddingBundle, save_bundle
from data.dataset import build_interaction_history
from data.io import write_json
from defend.common import get_defense_value, sample_negative_items
from train.early_stopping import build_early_stopping_controller
from utils.checkpoint import load_checkpoint, save_checkpoint, validate_recommender_checkpoint
from utils.progress import progress
from utils.sparse import build_recommender_matrices


class SALDefender(nn.Module):
    """接收两个用户表示拼接，输出其为社交边的单个logit。"""

    def __init__(self, input_dim: int, dropout: float = 0.5) -> None:
        """构造 SAL 原始多层判别器；最后一层输出单个关系 logit。"""

        super().__init__()
        hidden_dim = max(2, int(input_dim // 2))
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pair_features: torch.Tensor) -> torch.Tensor:
        """将 ``[B,2D]`` 拼接用户表示映射为 ``[B]`` 社交关系 logits。"""

        return self.net(pair_features).squeeze(-1)


class SALPairSampler:
    """从完整目标社交图采样等量有向正边和随机非边。"""

    def __init__(
        self,
        social_edges: list[tuple[int, int]],
        num_users: int,
        rng: random.Random,
    ) -> None:
        """从训练可见社交图建立有向正边表和邻接集合。"""

        self.num_users = num_users
        self.rng = rng
        self.adj_sets = [set() for _ in range(num_users)]
        self.pos_pairs: list[tuple[int, int]] = []
        unique_edges = set()
        for user_u, user_v in social_edges:
            if user_u == user_v or not (0 <= user_u < num_users) or not (0 <= user_v < num_users):
                continue
            edge = (min(user_u, user_v), max(user_u, user_v))
            if edge in unique_edges:
                continue
            unique_edges.add(edge)
            self.adj_sets[user_u].add(user_v)
            self.adj_sets[user_v].add(user_u)
            self.pos_pairs.append((user_u, user_v))
            self.pos_pairs.append((user_v, user_u))
        if not self.pos_pairs:
            raise ValueError("No valid social pairs were found for SAL pair sampling.")

    def _sample_positive(self) -> tuple[int, int]:
        """从可见有向社交正边中均匀抽取一条边。"""

        return self.pos_pairs[self.rng.randrange(len(self.pos_pairs))]

    def _sample_negative(self) -> tuple[int, int]:
        """随机抽取一条非自环且不在可见邻接中的有向非边。"""

        while True:
            user_u = self.rng.randrange(self.num_users)
            user_v = self.rng.randrange(self.num_users)
            if user_u != user_v and user_v not in self.adj_sets[user_u]:
                return user_u, user_v

    def sample_balanced(self, num_positive: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回随机打乱的平衡用户对及0/1标签。"""

        num_positive = max(1, int(num_positive))
        pos_pairs = [self._sample_positive() for _ in range(num_positive)]
        neg_pairs = [self._sample_negative() for _ in range(num_positive)]
        all_pairs = pos_pairs + neg_pairs
        labels = [1.0] * len(pos_pairs) + [0.0] * len(neg_pairs)
        permutation = torch.randperm(len(all_pairs), device=device)
        pair_u = torch.tensor([pair[0] for pair in all_pairs], dtype=torch.long, device=device)
        pair_v = torch.tensor([pair[1] for pair in all_pairs], dtype=torch.long, device=device)
        label_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
        return pair_u[permutation], pair_v[permutation], label_tensor[permutation]


def sal_pair_features(user_repr: torch.Tensor, pair_u: torch.Tensor, pair_v: torch.Tensor) -> torch.Tensor:
    """拼接用户u和v的表示作为SAL判别器输入。"""

    return torch.cat([user_repr[pair_u], user_repr[pair_v]], dim=-1)


def sal_distribution_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """度量正负对预测概率在均值和方差上的分布距离。"""

    probs = torch.sigmoid(logits)
    pos_probs = probs[labels > 0.5]
    neg_probs = probs[labels <= 0.5]
    if pos_probs.numel() == 0 or neg_probs.numel() == 0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    pos_mean = pos_probs.mean()
    neg_mean = neg_probs.mean()
    pos_var = pos_probs.var(unbiased=False)
    neg_var = neg_probs.var(unbiased=False)
    return torch.sqrt((pos_mean - neg_mean).pow(2) + (pos_var - neg_var).pow(2) + 1e-12)


class SALTargetTrainer:
    """交替训练SAL判别器与目标推荐器。"""

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        dataset_bundle: DatasetBundle,
        interactions: list[tuple[int, int, float]],
        social_edges: list[tuple[int, int]],
        output_dir: str,
        backbone_name: str,
        resume: bool,
        logger: logging.Logger | None = None,
    ) -> None:
        """创建 SAL 判别器、推荐器优化器、采样器及独立产物路径。

        判别器先最小化真实边/非边分类损失；随后冻结判别器参数，推荐器通过
        SAL 分布混淆损失缩小两类输出分布差异，同时保留推荐 BPR 目标。

        Args:
            model: 已创建的目标推荐器。
            config: 完整实验与 SAL 参数配置。
            dataset_bundle: 用户/物品规模和数据路径。
            interactions/social_edges: 目标训练交互和完整私有社交边。
            output_dir: Stage 1 防御产物目录。
            backbone_name: DESIGN 或 DiffNet++。
            resume: 是否继续兼容检查点。
            logger: 可选日志器。
        """

        # 1. 保存目标推荐器、公共训练样本和实验上下文。
        self.model = model
        self.config = config
        self.dataset_bundle = dataset_bundle
        self.interactions = interactions
        self.social_edges = social_edges
        self.output_dir = Path(output_dir)
        self.backbone_name = backbone_name
        self.resume = resume
        self.logger = logger
        self.stage_cfg = config["target"]
        self.defense_cfg = config.get("defense", {})
        self.defense_mode = str(self.defense_cfg.get("mode", "")).lower()
        if self.defense_mode != "sal":
            raise ValueError("SALTargetTrainer only supports defense mode 'sal'")
        self.device = next(model.parameters()).device
        # 2. 读取 SAL 权重、warmup、判别器轮数及关系对预算。
        self.embedding_dim = int(config["model"]["embedding_dim"])
        self.lambda_sal = float(get_defense_value(self.defense_cfg, "lambda_sal", 0.1, "lambda_priv", "pri_coef"))
        self.pri_ratio = float(get_defense_value(self.defense_cfg, "pri_ratio", 1.0))
        self.warmup_epochs = int(get_defense_value(self.defense_cfg, "warmup_epochs", 5, "defend_warm"))
        self.defender_epochs = int(get_defense_value(self.defense_cfg, "defender_epochs", 3, "pri_epoch"))
        self.defender_lr = float(get_defense_value(self.defense_cfg, "defender_lr", 0.01, "dfd_lr"))
        self.defender_batch_size = int(get_defense_value(self.defense_cfg, "defender_batch_size", 256))
        self.pair_batch_size = int(get_defense_value(self.defense_cfg, "pair_batch_size", 512))
        self.defender_dropout = float(get_defense_value(self.defense_cfg, "defender_dropout", 0.5))
        self.rng = random.Random(config["seed"])
        # 3. 创建关系判别器；它和推荐器由两套优化器交替更新。
        self.defender = SALDefender(input_dim=2 * self.embedding_dim, dropout=self.defender_dropout).to(self.device)
        self.model_optimizer = torch.optim.Adam(self.model.parameters(), lr=self.stage_cfg["lr"])
        self.defender_optimizer = torch.optim.Adam(self.defender.parameters(), lr=self.defender_lr)
        self.criterion = nn.BCEWithLogitsLoss()
        self.resume_checkpoint = None

        # 4. 所有模型、表示和诊断限制在当前 Stage 1 目录，避免覆盖其他防御。
        self.checkpoint_path = self.output_dir / "model.ckpt"
        self.user_embedding_path = self.output_dir / "user_embeddings.pt"
        self.item_embedding_path = self.output_dir / "item_embeddings.pt"
        self.metadata_path = self.output_dir / "metadata.json"
        self.bundle_path = self.output_dir / "embedding_bundle.json"

    def _log(self, message: str) -> None:
        """统一写入 SAL 训练日志或标准输出。"""

        if self.logger is not None:
            self.logger.info(message)
        else:
            print(message)

    def _load_resume_state(self) -> int:
        """校验训练通道检查点并恢复模型、判别器、优化器和早停状态。"""

        if not self.resume or not self.checkpoint_path.exists():
            return 0
        checkpoint = load_checkpoint(str(self.checkpoint_path), map_location=str(self.device))
        expected_implementation = (
            str(self.config.get("model", {}).get("implementation", ""))
            if self.backbone_name == "design"
            else None
        )
        validate_recommender_checkpoint(
            checkpoint,
            self.backbone_name,
            expected_implementation,
            expected_defense_mode=self.defense_mode,
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model_optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "defender_state" in checkpoint:
            self.defender.load_state_dict(checkpoint["defender_state"])
        if "defender_optimizer_state" in checkpoint:
            self.defender_optimizer.load_state_dict(checkpoint["defender_optimizer_state"])
        self.resume_checkpoint = checkpoint
        return int(checkpoint.get("epoch", -1)) + 1

    def _effective_pair_batch_size(self, num_batches_total: int, num_positive_pairs: int) -> int:
        """依据PRI比例把每轮社交对预算换算成单个推荐batch的对数。"""

        configured = max(1, self.pair_batch_size)
        if self.pri_ratio <= 0:
            return configured
        epoch_positive_budget = max(1, int(num_positive_pairs * min(self.pri_ratio, 1.0)))
        ratio_batch = max(1, epoch_positive_budget // max(1, num_batches_total))
        return max(1, min(configured, ratio_batch))

    def _train_defender_epoch(
        self,
        user_repr: torch.Tensor,
        pair_sampler: SALPairSampler,
        num_positive_pairs: int,
    ) -> tuple[float, float]:
        """冻结用户表示，先让SAL判别器学习当前社交泄漏信号。"""

        self.defender.train()
        total_loss = 0.0
        total_acc = 0.0
        num_steps = max(1, (num_positive_pairs + self.defender_batch_size - 1) // self.defender_batch_size)
        for _ in range(max(1, self.defender_epochs)):
            for _ in range(num_steps):
                pair_u, pair_v, labels = pair_sampler.sample_balanced(self.defender_batch_size, self.device)
                logits = self.defender(sal_pair_features(user_repr.detach(), pair_u, pair_v))
                loss = self.criterion(logits, labels)
                self.defender_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.defender.parameters(), 5.0)
                self.defender_optimizer.step()
                preds = (torch.sigmoid(logits.detach()) >= 0.5).float()
                total_loss += float(loss.item())
                total_acc += float((preds == labels).float().mean().item())
        denom = max(1, num_steps * max(1, self.defender_epochs))
        return total_loss / denom, total_acc / denom

    def train(self) -> EmbeddingBundle:
        """执行推荐warmup、SAL交替训练、早停和最终embedding导出。"""

        # 1. 构造推荐图、训练交互历史以及SAL平衡社交对采样器。
        self.output_dir.mkdir(parents=True, exist_ok=True)
        user_to_item, item_to_user, social_matrix = build_recommender_matrices(
            self.backbone_name,
            self.dataset_bundle.num_users,
            self.dataset_bundle.num_items,
            self.interactions,
            self.social_edges,
            device=self.device,
        )
        interaction_history = build_interaction_history(self.interactions)
        pair_sampler = SALPairSampler(
            social_edges=self.social_edges,
            num_users=self.dataset_bundle.num_users,
            rng=self.rng,
        )
        start_epoch = self._load_resume_state()
        batch_size = self.stage_cfg["batch_size"]
        num_batches_total = (len(self.interactions) + batch_size - 1) // batch_size
        sal_pair_batch_size = self._effective_pair_batch_size(num_batches_total, len(pair_sampler.pos_pairs))
        early_stopping = build_early_stopping_controller(
            config=self.config,
            stage_cfg_key="target",
            dataset_bundle=self.dataset_bundle,
            train_interactions=self.interactions,
            seed=int(self.config["seed"]),
            existing_checkpoint=self.resume_checkpoint,
            log=self._log,
        )

        for epoch in range(start_epoch, self.stage_cfg["epochs"]):
            # warmup后才启用SAL，避免模型尚未学到推荐语义时过早施加隐私约束。
            active = epoch >= self.warmup_epochs and self.lambda_sal > 0.0
            defender_loss = 0.0
            defender_acc = 0.0
            if active:
                self.model.eval()
                with torch.no_grad():
                    defender_user_repr, _ = self.model.compute_all_embeddings(user_to_item, item_to_user, social_matrix)
                defender_loss, defender_acc = self._train_defender_epoch(
                    user_repr=defender_user_repr,
                    pair_sampler=pair_sampler,
                    num_positive_pairs=max(1, int(len(pair_sampler.pos_pairs) * min(max(self.pri_ratio, 0.0), 1.0))),
                )

            self.rng.shuffle(self.interactions)
            self.model.train()
            self.defender.eval()
            epoch_loss = 0.0
            epoch_rec_loss = 0.0
            epoch_sal_loss = 0.0
            num_batches = 0
            batch_offsets = range(0, len(self.interactions), batch_size)
            batch_progress = progress(
                batch_offsets,
                total=num_batches_total,
                desc=(
                    f"target {self.defense_mode} epoch "
                    f"{epoch + 1}/{self.stage_cfg['epochs']}"
                ),
                leave=False,
            )
            for offset in batch_progress:
                batch = self.interactions[offset : offset + batch_size]
                user_ids = [entry[0] for entry in batch]
                pos_item_ids = [entry[1] for entry in batch]
                sample_weights = [1.0] * len(batch)
                neg_item_ids = sample_negative_items(
                    user_ids,
                    interaction_history=interaction_history,
                    num_items=self.dataset_bundle.num_items,
                    rng=self.rng,
                )

                user_tensor = torch.tensor(user_ids, dtype=torch.long, device=self.device)
                pos_tensor = torch.tensor(pos_item_ids, dtype=torch.long, device=self.device)
                neg_tensor = torch.tensor(neg_item_ids, dtype=torch.long, device=self.device)
                weight_tensor = torch.tensor(sample_weights, dtype=torch.float32, device=self.device)

                embedding_state = self.model.compute_all_embeddings_with_state(
                    user_to_item,
                    item_to_user,
                    social_matrix,
                )
                user_repr = embedding_state["user_repr"]
                rec_loss = self.model.recommendation_loss(
                    embedding_state=embedding_state,
                    user_ids=user_tensor,
                    pos_item_ids=pos_tensor,
                    neg_item_ids=neg_tensor,
                    sample_weights=weight_tensor,
                )
                sal_loss = torch.zeros((), device=self.device)
                total_loss = rec_loss
                if active:
                    pair_u, pair_v, labels = pair_sampler.sample_balanced(sal_pair_batch_size, self.device)
                    logits = self.defender(sal_pair_features(user_repr, pair_u, pair_v))
                    sal_loss = sal_distribution_loss(logits, labels)
                    # 梯度穿过已固定参数的判别器回到推荐器，使正负对输出分布靠近。
                    total_loss = rec_loss + self.lambda_sal * sal_loss

                self.model_optimizer.zero_grad()
                total_loss.backward()
                self.model_optimizer.step()

                epoch_loss += float(total_loss.item())
                epoch_rec_loss += float(rec_loss.item())
                epoch_sal_loss += float(sal_loss.item())
                num_batches += 1
                batch_progress.set_postfix(loss=f"{total_loss.item():.4f}")

            averages = {
                "loss": epoch_loss / max(1, num_batches),
                "rec_loss": epoch_rec_loss / max(1, num_batches),
                "sal_loss": epoch_sal_loss / max(1, num_batches),
                "defender_loss": defender_loss,
                "defender_acc": defender_acc,
                "sal_weight": self.lambda_sal,
                "sal_pair_batch_size": float(sal_pair_batch_size),
            }
            validation_metrics: dict[str, float] = {}
            validation_score = None
            validation_improved = False
            stop_flag = False
            if early_stopping is not None and early_stopping.should_validate(epoch):
                validation_metrics = early_stopping.evaluate(
                    model=self.model,
                    user_to_item=user_to_item,
                    item_to_user=item_to_user,
                    social_matrix=social_matrix,
                    device=self.device,
                )
                validation_score, validation_improved, stop_flag = early_stopping.update(
                    epoch=epoch,
                    metrics=validation_metrics,
                    model=self.model,
                )
                self._log(
                    "[early-stopping] "
                    f"epoch {epoch + 1} score={validation_score:.6f} "
                    f"HR@5={validation_metrics['hr_at_5']:.4f} HR@10={validation_metrics['hr_at_10']:.4f} "
                    f"NDCG@5={validation_metrics['ndcg_at_5']:.4f} "
                    f"NDCG@10={validation_metrics['ndcg_at_10']:.4f} "
                    f"improved={validation_improved} "
                    f"bad_count={early_stopping.bad_count}/{early_stopping.settings.patience}"
                )

            checkpoint_payload = {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "target_social_graph_protocol": self.config["target"]["target_social_graph_protocol"],
                "target_social_graph_sha256": self.config["target"]["target_social_graph_sha256"],
                "num_target_social_edges": self.config["target"]["num_target_social_edges"],
                "attacker_observed_graph_sha256": self.config["target"]["attacker_observed_graph_sha256"],
                "optimizer_state": self.model_optimizer.state_dict(),
                "defender_state": self.defender.state_dict(),
                "defender_optimizer_state": self.defender_optimizer.state_dict(),
                "backbone": self.backbone_name,
                "model_implementation": getattr(self.model, "implementation", None),
                "defense_enabled": True,
                "defense_mode": self.defense_mode,
                "config": self.config,
            }
            if early_stopping is not None:
                checkpoint_payload.update(early_stopping.checkpoint_payload())
            save_checkpoint(str(self.checkpoint_path), checkpoint_payload)
            metadata_payload = {
                "stage": "target",
                "backbone": self.backbone_name,
                "model_implementation": getattr(self.model, "implementation", None),
                "defense_enabled": True,
                "defense_mode": self.defense_mode,
                "epoch": epoch,
                **averages,
            }
            if validation_metrics:
                metadata_payload["validation"] = validation_metrics
                metadata_payload["validation_score"] = validation_score
                metadata_payload["validation_improved"] = validation_improved
            if early_stopping is not None:
                metadata_payload.update(early_stopping.metadata_payload())
            write_json(self.metadata_path, metadata_payload)
            self._log(
                f"[target/{self.defense_mode}] "
                f"epoch {epoch + 1}/{self.stage_cfg['epochs']} "
                f"loss={averages['loss']:.6f} rec={averages['rec_loss']:.6f} "
                f"sal={averages['sal_loss']:.6f} defender_loss={defender_loss:.6f} "
                f"defender_acc={defender_acc:.4f} sal_weight={self.lambda_sal:.6f}"
            )
            if stop_flag:
                self._log(
                    f"[early-stopping] Stop at epoch {epoch + 1}; best epoch is {early_stopping.best_epoch + 1}."
                )
                break

        if early_stopping is not None and early_stopping.load_best_model(self.model):
            self._log(f"[early-stopping] Loaded best model from epoch {early_stopping.best_epoch + 1}.")
        self.model.eval()
        with torch.no_grad():
            user_repr, item_repr = self.model.compute_all_embeddings(user_to_item, item_to_user, social_matrix)
        torch.save(user_repr.cpu(), self.user_embedding_path)
        torch.save(item_repr.cpu(), self.item_embedding_path)
        embedding_bundle = EmbeddingBundle(
            checkpoint_path=str(self.checkpoint_path),
            user_embedding_path=str(self.user_embedding_path),
            item_embedding_path=str(self.item_embedding_path),
            metadata_path=str(self.metadata_path),
        )
        save_bundle(str(self.bundle_path), embedding_bundle)
        return embedding_bundle
