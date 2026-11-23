"""Stage 3固定排名五段残差Transformer训练与用户表示缓存生成。

目标Top-K先按顺序划成五段并对影子物品embedding做对数排名池化；Transformer仅学习
五段之间的上下文。最终拼接冻结影子用户embedding和五个token得到384维表示。
训练正样本来自observed社交边，负用户只排除自身和observed邻居；验证边仅用于早停。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from attacks.diagnostics import representation_diagnostics
from attacks.losses import relation_contrastive_loss
from attacks.sampling import UNIFORM_NEGATIVE_SAMPLING_METHOD, UniformUserNegativeSampler
from data.bundle import (
    EmbeddingBundle,
    RANK_TRANSFORMER_ENCODER_METHOD,
    SINGLE_TOKEN_RANK_TRANSFORMER_METHOD,
    RANK_TRANSFORMER_NO_SHADOW_USER_METHOD,
    UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD,
    USER_REPR_CACHE_SCHEMA_VERSION,
    UserReprCache,
    load_bundle,
    save_bundle,
)
from data.dataset import EdgeDataset
from data.io import read_json, read_pairs_csv, read_topk_csv, write_json
from models.rank_pooling import pool_fixed_rank_segments, pool_uniform_rank_segments
from models.user_encoder import UserRepresentationEncoder
from train.recommender_common import load_dataset_bundle
from train.target_graph import sha256_file
from utils.artifacts import get_data_dir, get_split_dir, get_stage_dir
from train.ours_shadow import audit_shadow, source_contract
from train.shadow_early_stopping import file_sha256, require_contract
from utils.checkpoint import checkpoint_exists, load_checkpoint, save_checkpoint
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.metrics import roc_auc
from utils.model_selection import AucEarlyStopper, AucEarlyStoppingSettings
from utils.progress import progress
from utils.seed import set_seed


ENCODER_TRAINING_STRATEGY = "uniform_cached_negative_infonce_v1"
RANK_WEIGHTINGS = {"log", "uniform"}


def build_ranked_item_tensors(
    topk: dict[int, list[int]],
    num_users: int,
    num_items: int,
    topk_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把变长Top-K字典整理成固定 ``[U,K]`` 物品ID和有效位置mask。"""

    if topk_length <= 0:
        raise ValueError("topk_length must be positive")
    item_ids = torch.zeros((num_users, topk_length), dtype=torch.long)
    item_mask = torch.zeros((num_users, topk_length), dtype=torch.bool)
    for user_id, ranked_items in topk.items():
        if not 0 <= user_id < num_users:
            raise ValueError(f"Top-K contains out-of-range user id {user_id}")
        selected = ranked_items[:topk_length]
        if any(item_id < 0 or item_id >= num_items for item_id in selected):
            raise ValueError(f"Top-K contains an out-of-range item for user {user_id}")
        if selected:
            length = len(selected)
            item_ids[user_id, :length] = torch.tensor(selected, dtype=torch.long)
            item_mask[user_id, :length] = True
    return item_ids, item_mask


@torch.inference_mode()
def precompute_rank_tokens(
    ranked_item_ids: torch.Tensor,
    ranked_item_mask: torch.Tensor,
    shadow_item_embeddings: torch.Tensor,
    *,
    num_rank_segments: int,
    batch_size: int,
    device: torch.device,
    rank_weighting: str = "log",
) -> tuple[torch.Tensor, torch.Tensor]:
    """分批查找冻结影子物品 embedding 并预计算五个固定排名段 token。

    Args:
        ranked_item_ids: 目标推荐列表物品 ID，形状 ``[U,K]``。
        ranked_item_mask: 推荐位置有效 mask，形状 ``[U,K]``。
        shadow_item_embeddings: 冻结影子物品表示 ``[I,D]``。
        num_rank_segments: 固定排名段数。
        batch_size: 单次池化的用户数。
        device: 执行查表和池化的设备。
        rank_weighting: ``log`` 正式权重或 ``uniform`` 消融权重。

    Returns:
        CPU 上的排名 token ``[U,S,D]`` 与有效段 mask ``[U,S]``。
    """

    # 1. 选择正式对数池化或仅供消融的均匀池化。
    if rank_weighting not in RANK_WEIGHTINGS:
        raise ValueError(
            f"Unsupported rank weighting {rank_weighting!r}; expected one of {sorted(RANK_WEIGHTINGS)}"
        )
    pooling_fn = (
        pool_fixed_rank_segments if rank_weighting == "log" else pool_uniform_rank_segments
    )
    token_batches: list[torch.Tensor] = []
    mask_batches: list[torch.Tensor] = []
    # 2. 分批查表和池化，避免一次把全部 ``[U,K,D]`` 张量放入显存。
    for start in range(0, ranked_item_ids.shape[0], batch_size):
        stop = min(start + batch_size, ranked_item_ids.shape[0])
        ids = ranked_item_ids[start:stop].to(device)
        item_mask = ranked_item_mask[start:stop].to(device)
        item_embeddings = shadow_item_embeddings[ids]
        tokens, token_mask = pooling_fn(
            item_embeddings,
            item_mask,
            num_segments=num_rank_segments,
        )
        token_batches.append(tokens.cpu())
        mask_batches.append(token_mask.cpu())
    # 3. 拼回 CPU 冻结缓存并进行有限性检查；训练时只更新 Transformer。
    rank_tokens = torch.cat(token_batches, dim=0)
    rank_mask = torch.cat(mask_batches, dim=0).bool()
    if not torch.isfinite(rank_tokens).all():
        raise FloatingPointError("Fixed rank tokens contain NaN or Inf")
    return rank_tokens, rank_mask


def encode_live_user_occurrences(
    encoder: UserRepresentationEncoder,
    occurrence_user_ids: torch.Tensor,
    shadow_user_embeddings: torch.Tensor | None,
    rank_tokens: torch.Tensor,
    rank_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """去重一个训练batch中的用户ID，只编码一次再恢复原出现顺序。"""

    if occurrence_user_ids.ndim != 1 or occurrence_user_ids.numel() == 0:
        raise ValueError("occurrence_user_ids must be a non-empty vector")
    unique_ids, inverse = torch.unique(occurrence_user_ids, sorted=False, return_inverse=True)
    unique_repr = encoder(
        None if shadow_user_embeddings is None else shadow_user_embeddings[unique_ids],
        rank_tokens[unique_ids],
        rank_mask[unique_ids],
    )
    return unique_repr[inverse], int(unique_ids.numel())


@torch.inference_mode()
def compute_all_user_outputs(
    encoder: UserRepresentationEncoder,
    shadow_user_embeddings: torch.Tensor | None,
    rank_tokens: torch.Tensor,
    rank_mask: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, dict]:
    """无梯度生成全用户表示，并统计 Transformer 改变量和塌缩诊断。

    Args:
        encoder: 已选中的残差 Transformer 用户编码器。
        shadow_user_embeddings: 冻结影子用户表示 ``[U,D]``，删除该分支时传 None。
        rank_tokens: 冻结五段排名 token ``[U,5,D]``。
        rank_mask: 有效段 mask ``[U,5]``。
        batch_size: 推理批大小。
        seed: 表示诊断抽样种子。

    Returns:
        冻结用户表示及表示塌缩/残差改变量诊断。
    """

    # 1. 切换推理模式并分批编码，禁止生成参数梯度。
    encoder.eval()
    representations: list[torch.Tensor] = []
    delta_squared = 0.0
    token_squared = 0.0
    # 2. 同时累计残差改变量，用于判断 Transformer 是否实际利用排名 token。
    for start in range(0, rank_tokens.shape[0], batch_size):
        stop = min(start + batch_size, rank_tokens.shape[0])
        user_repr, contextual_tokens = encoder.encode_with_tokens(
            None if shadow_user_embeddings is None else shadow_user_embeddings[start:stop],
            rank_tokens[start:stop],
            rank_mask[start:stop],
        )
        representations.append(user_repr.cpu())
        valid = rank_mask[start:stop].unsqueeze(-1).to(contextual_tokens.dtype)
        delta = (contextual_tokens - rank_tokens[start:stop]) * valid
        raw = rank_tokens[start:stop] * valid
        delta_squared += float(delta.square().sum().item())
        token_squared += float(raw.square().sum().item())
    # 3. 拼接全用户表示并计算塌缩、有效段等科研诊断。
    user_representations = torch.cat(representations, dim=0).contiguous()
    diagnostics = representation_diagnostics(user_representations, seed=seed)
    diagnostics.update(
        {
            "average_valid_rank_segments": float(rank_mask.sum(dim=1).float().mean().item()),
            "empty_rank_segment_rate": float((~rank_mask).float().mean().item()),
            "transformer_delta_ratio": (delta_squared / max(token_squared, 1e-12)) ** 0.5,
        }
    )
    return user_representations, diagnostics


@torch.inference_mode()
def cosine_pair_auc(
    user_representations: torch.Tensor,
    positive_pairs: list[tuple[int, int]],
    negative_pairs: list[tuple[int, int]],
) -> float:
    """以用户表示余弦相似度计算Stage 3验证关系AUC。"""

    if not positive_pairs or not negative_pairs:
        raise ValueError("Stage 3 validation requires both positive and negative pairs")
    pairs = positive_pairs + negative_pairs
    left = torch.tensor([pair[0] for pair in pairs], dtype=torch.long)
    right = torch.tensor([pair[1] for pair in pairs], dtype=torch.long)
    scores = F.cosine_similarity(
        user_representations[left],
        user_representations[right],
        dim=-1,
    ).tolist()
    labels = [1] * len(positive_pairs) + [0] * len(negative_pairs)
    return float(roc_auc(scores, labels))


def validate_encoder_checkpoint(
    checkpoint: dict,
    representation_dim: int,
    encoder_method: str,
    training_strategy: str,
    source_topk_sha256: str,
    source_contract_expected: dict | None = None,
) -> None:
    """拒绝旧缓存、结构错配，以及同Top-K但来自不同影子最佳模型的检查点。"""

    if (
        checkpoint.get("encoder_method") != encoder_method
        or checkpoint.get("cache_schema_version") != USER_REPR_CACHE_SCHEMA_VERSION
        or checkpoint.get("training_strategy") != training_strategy
        or checkpoint.get("representation_dim") != representation_dim
        or checkpoint.get("source_topk_sha256") != source_topk_sha256
    ):
        raise ValueError(
            "Stage 3 checkpoint is incompatible with fixed-rank Transformer training. "
            "Remove old Stage 3/4 outputs or disable resume, then rerun Stage 3."
        )

    # 额外绑定影子最佳模型，而非仅凭相同Top-K复用旧编码器。
    if source_contract_expected is not None:
        require_contract(checkpoint, source_contract_expected, "Ours encoder checkpoint")


def _checkpoint_payload(
    *,
    epoch: int,
    encoder: UserRepresentationEncoder,
    optimizer: torch.optim.Optimizer,
    stopper: AucEarlyStopper,
    encoder_method: str,
    training_strategy: str,
    negative_sampling_method: str,
    source_topk_sha256: str,
    config: dict,
) -> dict:
    """组装Stage 3模型、优化器、早停器和方法标识检查点。"""

    return {
        **source_contract(config),
        "epoch": int(epoch),
        "model_state": encoder.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "early_stopping_state": stopper.state_dict(),
        "encoder_method": encoder_method,
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "training_strategy": training_strategy,
        "negative_sampling_method": negative_sampling_method,
        "representation_dim": encoder.representation_dim,
        "source_topk_sha256": source_topk_sha256,
        "config": config,
    }


def main() -> None:
    """训练残差Transformer，恢复验证最佳状态并保存最终用户表示缓存。"""

    # 1. 加载Stage 1 Top-K、Stage 2冻结embedding及observed/validation社交边。
    parser = argparse.ArgumentParser(
        description="Train the fixed-rank residual Transformer with relation InfoNCE."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact_dir", default=None)
    parser.add_argument("--stage3_dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    data_dir = get_data_dir(config, args.artifact_dir)
    source_root = config.get("ablation", {}).get("source_experiment_root")
    if source_root:
        topk_dir = str(Path(source_root).parent.parent / "common" / "target_topk")
        stage2_dir = str(Path(source_root) / "stage2_shadow")
    else:
        topk_dir = get_stage_dir(config, "target_topk", args.artifact_dir)
        stage2_dir = get_stage_dir(config, "stage2_shadow", args.artifact_dir)
    stage3_dir = args.stage3_dir or get_stage_dir(config, "stage3_encoder", args.artifact_dir)
    Path(stage3_dir).mkdir(parents=True, exist_ok=True)
    split_dir = get_split_dir(config, args.artifact_dir)
    logger = get_logger("train_encoder_contrastive", str(Path(stage3_dir) / "train.log"))
    log_config(logger, config)

    dataset_bundle = load_dataset_bundle(str(Path(data_dir) / "prepared" / "dataset_bundle.json"))
    embedding_dim = int(config["model"]["embedding_dim"])
    encoder_cfg = config["encoder"]
    rank_weighting = str(encoder_cfg.get("rank_weighting", "log"))
    if rank_weighting not in RANK_WEIGHTINGS:
        raise ValueError(
            f"Unsupported encoder.rank_weighting={rank_weighting!r}; "
            f"expected one of {sorted(RANK_WEIGHTINGS)}"
        )
    encoder_method = (
        RANK_TRANSFORMER_ENCODER_METHOD
        if rank_weighting == "log"
        else UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD
    )
    ablation_name = config.get("ablation", {}).get("name")
    include_shadow_user = ablation_name != "no_shadow_user"
    if not include_shadow_user:
        encoder_method = RANK_TRANSFORMER_NO_SHADOW_USER_METHOD
    # 单 token 消融用原对数折扣聚合整榜，仍通过原残差 Transformer。
    single_token = ablation_name == "no_rank_segments"
    if single_token:
        if rank_weighting != "log":
            raise ValueError("no_rank_segments requires the original log-rank weighting")
        encoder_method = SINGLE_TOKEN_RANK_TRANSFORMER_METHOD
    training_strategy = ENCODER_TRAINING_STRATEGY
    negative_sampling_method = UNIFORM_NEGATIVE_SAMPLING_METHOD
    num_segments = int(encoder_cfg["num_rank_segments"])
    topk_length = int(config["target"]["topk"])
    expected_segments = 1 if single_token else 5
    if num_segments != expected_segments:
        raise ValueError(f"This encoder requires num_rank_segments={expected_segments}")
    if topk_length < num_segments or topk_length % num_segments != 0:
        raise ValueError(
            f"target.topk must be at least {num_segments} and divisible by num_rank_segments; "
            f"got target.topk={topk_length}"
        )

    topk_path = Path(topk_dir) / "topk_target.csv"
    source_topk_sha256 = sha256_file(topk_path)
    shadow_bundle = load_bundle(str(Path(stage2_dir) / "embedding_bundle.json"), EmbeddingBundle)
    if shadow_bundle.source_topk_sha256 != source_topk_sha256:
        raise ValueError("Stage 2 shadow embeddings and target Top-K SHA256 do not match")
    # 影子训练协议和全部导出通过审计后，才允许训练或恢复编码器。
    config["experiment"]["ours_source_contract"] = audit_shadow(
        config, Path(stage2_dir), topk_path, Path(split_dir) / "observed_edges.csv",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shadow_users = None
    if include_shadow_user:
        shadow_users = torch.load(Path(stage2_dir) / "user_embeddings.pt", map_location="cpu").float()
        if tuple(shadow_users.shape) != (dataset_bundle.num_users, embedding_dim):
            raise ValueError("Shadow user embedding shape does not match dataset/config")
        shadow_users = shadow_users.to(device)
    shadow_items = torch.load(Path(stage2_dir) / "item_embeddings.pt", map_location="cpu").float()
    if tuple(shadow_items.shape) != (dataset_bundle.num_items, embedding_dim):
        raise ValueError("Shadow item embedding shape does not match dataset/config")

    topk = read_topk_csv(topk_path)
    # 2. 预计算排名 token；影子用户和物品 embedding 全程冻结。
    ranked_ids, ranked_mask = build_ranked_item_tensors(
        topk,
        dataset_bundle.num_users,
        dataset_bundle.num_items,
        topk_length,
    )
    observed_edges = read_pairs_csv(Path(split_dir) / "observed_edges.csv")
    val_pos = read_pairs_csv(Path(split_dir) / "val_pos.csv")
    val_neg = read_pairs_csv(Path(split_dir) / "val_neg.csv")

    shadow_items = shadow_items.to(device)
    rank_tokens, rank_mask = precompute_rank_tokens(
        ranked_ids,
        ranked_mask,
        shadow_items,
        num_rank_segments=num_segments,
        batch_size=int(encoder_cfg["batch_size"]),
        device=device,
        rank_weighting=rank_weighting,
    )
    del shadow_items, ranked_ids, ranked_mask
    rank_tokens = rank_tokens.to(device)
    rank_mask = rank_mask.to(device)

    encoder = UserRepresentationEncoder(
        embedding_dim=embedding_dim,
        num_layers=int(encoder_cfg["layers"]),
        num_heads=int(encoder_cfg["heads"]),
        ffn_dim=int(encoder_cfg["ffn_dim"]),
        dropout=float(encoder_cfg["dropout"]),
        num_rank_segments=num_segments,
        residual_scale=float(encoder_cfg["residual_scale"]),
        include_shadow_user=include_shadow_user,
    ).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=float(encoder_cfg["lr"]))
    settings = AucEarlyStoppingSettings.from_mapping(encoder_cfg.get("early_stopping"))
    stopper = AucEarlyStopper(settings)
    allow_initialization_fallback = bool(
        encoder_cfg.get("allow_initialization_fallback", True)
    )

    best_path = str(Path(stage3_dir) / "encoder.ckpt")
    last_path = str(Path(stage3_dir) / "encoder_last.ckpt")
    metadata_path = str(Path(stage3_dir) / "metadata.json")
    history: list[dict] = []
    start_epoch = 1
    resume = bool(config["experiment"].get("resume", False))
    if resume and (checkpoint_exists(last_path) or checkpoint_exists(best_path)):
        resume_path = last_path if checkpoint_exists(last_path) else best_path
        checkpoint = load_checkpoint(resume_path, map_location=str(device))
        validate_encoder_checkpoint(
            checkpoint,
            encoder.representation_dim,
            encoder_method,
            training_strategy,
            source_topk_sha256,
            source_contract(config),
        )
        encoder.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        stopper.load_state_dict(checkpoint["early_stopping_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if Path(metadata_path).exists():
            history = read_json(metadata_path).get("epochs", [])

    current_repr, initial_diagnostics = compute_all_user_outputs(
        encoder,
        shadow_users,
        rank_tokens,
        rank_mask,
        batch_size=int(encoder_cfg["batch_size"]),
        seed=int(config["seed"]),
    )
    if not history:
        initial_auc = cosine_pair_auc(current_repr, val_pos, val_neg)
        initialization_already_registered = (
            allow_initialization_fallback and stopper.best_epoch == 0
        )
        if allow_initialization_fallback and not initialization_already_registered:
            improved, _ = stopper.update(0, initial_auc)
            assert improved
        initial_record = {
            "epoch": 0,
            "phase": "initialization",
            "validation_auc": initial_auc,
            "average_train_loss": None,
            "negative_sampling_method": negative_sampling_method,
            **initial_diagnostics,
        }
        history.append(initial_record)
        if allow_initialization_fallback and not checkpoint_exists(best_path):
            save_checkpoint(
                best_path,
                _checkpoint_payload(
                    epoch=0,
                    encoder=encoder,
                    optimizer=optimizer,
                    stopper=stopper,
                    encoder_method=encoder_method,
                    training_strategy=training_strategy,
                    negative_sampling_method=negative_sampling_method,
                    source_topk_sha256=source_topk_sha256,
                    config=config,
                ),
            )
        logger.info("Initialization | val_auc=%.6f", initial_auc)

    negative_repr_cache = current_repr.to(device).detach()
    uniform_sampler = UniformUserNegativeSampler(
        num_users=dataset_bundle.num_users,
        observed_edges=observed_edges,
        num_negatives=int(encoder_cfg["num_negatives"]),
        seed=int(config["seed"]),
    )
    edge_dataset = EdgeDataset(observed_edges, bidirectional=True)
    max_epochs = int(encoder_cfg["epochs"])

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_started = time.perf_counter()
        uniform_sampler.set_epoch(epoch)
        loader_generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        edge_loader = DataLoader(
            edge_dataset,
            batch_size=int(encoder_cfg["batch_size"]),
            shuffle=True,
            generator=loader_generator,
        )
        encoder.train()
        loss_total = 0.0
        batch_count = 0
        live_occurrences = 0
        unique_live_users = 0
        edge_progress = progress(
            edge_loader,
            total=len(edge_loader),
            desc=f"encoder epoch {epoch}/{max_epochs}",
            leave=False,
        )
        for anchors, positives in edge_progress:
            anchor_ids = anchors.to(device).long()
            positive_ids = positives.to(device).long()
            negative_ids = uniform_sampler.sample_batch(anchor_ids, positive_ids)
            occurrence_ids = torch.cat([anchor_ids, positive_ids], dim=0)
            occurrence_repr, unique_count = encode_live_user_occurrences(
                encoder,
                occurrence_ids,
                shadow_users,
                rank_tokens,
                rank_mask,
            )
            batch_size = anchor_ids.shape[0]
            loss = relation_contrastive_loss(
                occurrence_repr[:batch_size],
                occurrence_repr[batch_size:],
                negative_repr_cache[negative_ids],
                temperature=float(encoder_cfg["tau"]),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item())
            batch_count += 1
            live_occurrences += int(occurrence_ids.numel())
            unique_live_users += unique_count
            edge_progress.set_postfix(loss=f"{loss.item():.4f}")

        current_repr, diagnostics = compute_all_user_outputs(
            encoder,
            shadow_users,
            rank_tokens,
            rank_mask,
            batch_size=int(encoder_cfg["batch_size"]),
            seed=int(config["seed"]) + epoch,
        )
        negative_repr_cache = current_repr.to(device).detach()
        val_auc = cosine_pair_auc(current_repr, val_pos, val_neg)
        improved, should_stop = stopper.update(epoch, val_auc)
        epoch_record = {
            "epoch": epoch,
            "phase": "training",
            "average_train_loss": loss_total / max(1, batch_count),
            "validation_auc": val_auc,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "negative_sampling_method": negative_sampling_method,
            "negative_sampling_phase": "uniform",
            "negative_representation_mode": "previous_epoch_detached_cache",
            "unique_live_encode_ratio": unique_live_users / max(1, live_occurrences),
            "validation_improved": improved,
            **diagnostics,
        }
        history = [record for record in history if record.get("epoch") != epoch]
        history.append(epoch_record)
        history.sort(key=lambda record: record["epoch"])

        payload = _checkpoint_payload(
            epoch=epoch,
            encoder=encoder,
            optimizer=optimizer,
            stopper=stopper,
            encoder_method=encoder_method,
            training_strategy=training_strategy,
            negative_sampling_method=negative_sampling_method,
            source_topk_sha256=source_topk_sha256,
            config=config,
        )
        save_checkpoint(last_path, payload)
        if improved:
            save_checkpoint(best_path, payload)
        write_json(
            metadata_path,
            {
                **source_contract(config),
                "encoder_method": encoder_method,
                "encoder_architecture": "residual_rank_tokens",
                "allow_initialization_fallback": allow_initialization_fallback,
                "rank_weighting": rank_weighting,
                "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
                "training_strategy": training_strategy,
                "negative_sampling_method": negative_sampling_method,
                "representation_dim": encoder.representation_dim,
                "source_topk_sha256": source_topk_sha256,
                "early_stopping": stopper.state_dict(),
                "epochs": history,
                "latest": epoch_record,
            },
        )
        logger.info(
            "Epoch %s/%s | loss=%.6f | val_auc=%.6f | best=%.6f@%s | "
            "delta_ratio=%.4f | seconds=%.1f",
            epoch,
            max_epochs,
            epoch_record["average_train_loss"],
            val_auc,
            stopper.best_score,
            stopper.best_epoch,
            diagnostics["transformer_delta_ratio"],
            epoch_record["epoch_seconds"],
        )
        if should_stop:
            logger.info("Early stopping selected epoch %s", stopper.best_epoch)
            break

    selected_path = best_path if settings.enabled else last_path
    selected_checkpoint = load_checkpoint(selected_path, map_location=str(device))
    validate_encoder_checkpoint(
        selected_checkpoint,
        encoder.representation_dim,
        encoder_method,
        training_strategy,
        source_topk_sha256,
        source_contract(config),
    )
    encoder.load_state_dict(selected_checkpoint["model_state"])
    final_repr, final_diagnostics = compute_all_user_outputs(
        encoder,
        shadow_users,
        rank_tokens,
        rank_mask,
        batch_size=int(encoder_cfg["batch_size"]),
        seed=int(config["seed"]),
    )
    user_repr_path = str(Path(stage3_dir) / "user_representations.pt")
    torch.save(final_repr, user_repr_path)
    metadata_payload = {
        **source_contract(config),
        "user_representation_sha256": file_sha256(user_repr_path),
        "encoder_checkpoint_sha256": file_sha256(selected_path),
        "encoder_method": encoder_method,
        "encoder_architecture": "residual_rank_tokens",
        "allow_initialization_fallback": allow_initialization_fallback,
        "rank_weighting": rank_weighting,
        "num_rank_segments": num_segments,
        "token_source": "fixed_rank",
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "training_strategy": training_strategy,
        "negative_sampling_method": negative_sampling_method,
        "held_out_labels_used_for_negative_sampling": False,
        "representation_dim": encoder.representation_dim,
        "source_topk_sha256": source_topk_sha256,
        "selected_epoch": int(selected_checkpoint["epoch"]),
        "best_validation_auc": stopper.best_score,
        "stopped_early": stopper.stopped_early,
        "early_stopping": stopper.state_dict(),
        "final_diagnostics": final_diagnostics,
        "epochs": history,
        "latest": history[-1] if history else None,
    }
    write_json(metadata_path, metadata_payload)
    save_bundle(
        str(Path(stage3_dir) / "user_repr_cache.json"),
        UserReprCache(
            schema_version=USER_REPR_CACHE_SCHEMA_VERSION,
            encoder_method=encoder_method,
            encoder_checkpoint_path=selected_path,
            user_representation_path=user_repr_path,
            representation_dim=encoder.representation_dim,
            metadata_path=metadata_path,
            source_topk_sha256=source_topk_sha256,
        ),
    )
    logger.info(
        "Saved fixed-rank Transformer representation: architecture=%s weighting=%s shape=%s selected_epoch=%s",
        "residual_rank_tokens",
        rank_weighting,
        tuple(final_repr.shape),
        selected_checkpoint["epoch"],
    )


if __name__ == "__main__":
    main()
