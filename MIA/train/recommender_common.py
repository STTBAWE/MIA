"""Stage 1和Stage 2共用的推荐器创建、训练、恢复与产物保存。

本模块统一DESIGN/DiffNet++接口、负物品采样和图矩阵构造。SAL 保留专用训练器；
Jaccard 复用标准 BPR，非朋友均值和相似非朋友在同一循环增加 MSE。影子训练不加防御。
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Callable, Protocol

import torch

from data.bundle import DatasetBundle, EmbeddingBundle, load_bundle, save_bundle
from data.dataset import build_interaction_history
from data.io import read_json, write_json
from defend.common import get_defense_mode, is_target_defense_enabled
from defend.sal import SALTargetTrainer
from models.design import DESIGN_IMPLEMENTATION, DESIGNRecommender
from models.diffnetpp import DiffNetPPRecommender
from train.early_stopping import build_early_stopping_controller
from utils.checkpoint import load_checkpoint, save_checkpoint, validate_recommender_checkpoint
from utils.progress import progress
from utils.sparse import build_recommender_matrices


def load_dataset_bundle(bundle_path: str) -> DatasetBundle:
    """读取预处理阶段保存的标准数据清单。"""

    return load_bundle(bundle_path, DatasetBundle)  # type: ignore[return-value]


class GraphRecommender(Protocol):
    """两个推荐骨干必须实现的训练与全排序最小接口。"""

    def compute_all_embeddings(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """传播整张图并返回 ``[U,D]`` 用户表示与 ``[I,D]`` 物品表示。"""

        ...

    def compute_all_embeddings_with_state(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """返回最终表示及社交/行为分支中间状态，供防御损失使用。"""

        ...

    def recommendation_loss(
        self,
        embedding_state: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        """计算一个 batch 的加权推荐损失并保留到模型参数的梯度。"""

        ...

    def full_sort_scores(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
    ) -> torch.Tensor:
        """计算给定用户对全部物品的分数矩阵，形状 ``[B,I]``。"""

        ...


def get_stage_backbone_name(config: dict, stage_cfg_key: str) -> str:
    """分别解析目标和影子阶段使用的推荐器骨干。"""

    recommender_cfg = config.get("recommender", {})
    if stage_cfg_key == "target":
        return str(recommender_cfg.get("target_backbone", "design")).lower()
    if stage_cfg_key == "shadow":
        return str(recommender_cfg.get("shadow_backbone", "design")).lower()
    raise ValueError(f"Unsupported recommender stage key: {stage_cfg_key!r}")


def create_design_model(config: dict, dataset_bundle: DatasetBundle, device: torch.device) -> DESIGNRecommender:
    """校验SMIA-main实现标识后创建三分支DESIGN。"""

    model_cfg = config["model"]
    implementation = str(model_cfg.get("implementation", ""))
    if implementation != DESIGN_IMPLEMENTATION:
        raise ValueError(
            "DESIGN configuration must declare the aligned implementation "
            f"{DESIGN_IMPLEMENTATION!r}; got {implementation!r}."
        )
    return DESIGNRecommender(
        num_users=dataset_bundle.num_users,
        num_items=dataset_bundle.num_items,
        embedding_dim=model_cfg["embedding_dim"],
        num_layers=model_cfg["num_layers"],
        reg_weight=model_cfg["reg_weight"],
        distill_weight=model_cfg.get("distill_weight", 0.0),
    ).to(device)


def create_diffnetpp_model(
    config: dict,
    dataset_bundle: DatasetBundle,
    device: torch.device,
) -> DiffNetPPRecommender:
    """根据公共维度和DiffNet++专用配置创建模型。"""

    shared_model_cfg = config["model"]
    model_cfg = config["diffnetpp_model"]
    return DiffNetPPRecommender(
        num_users=dataset_bundle.num_users,
        num_items=dataset_bundle.num_items,
        embedding_dim=shared_model_cfg["embedding_dim"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        reg_weight=model_cfg["reg_weight"],
        attention_hidden_dim=model_cfg["attention_hidden_dim"],
    ).to(device)


def create_recommender_model(
    config: dict,
    dataset_bundle: DatasetBundle,
    device: torch.device,
    stage_cfg_key: str,
) -> GraphRecommender:
    """按阶段骨干名称统一创建DESIGN或DiffNet++。"""

    backbone_name = get_stage_backbone_name(config, stage_cfg_key)
    if backbone_name == "design":
        return create_design_model(config, dataset_bundle, device)
    if backbone_name == "diffnetpp":
        return create_diffnetpp_model(config, dataset_bundle, device)
    raise ValueError(f"Unsupported recommender backbone: {backbone_name!r}")


def sample_negative_items(
    batch_users: list[int],
    interaction_history: dict[int, set[int]],
    num_items: int,
    rng: random.Random,
) -> list[int]:
    """只排除当前训练交互历史，为每个用户采样一个负物品。"""

    negative_items: list[int] = []
    all_items = list(range(num_items))
    for user_id in batch_users:
        seen_items = interaction_history[user_id]
        if len(seen_items) >= num_items:
            raise ValueError("A user has interacted with every item; negative sampling is impossible.")
        candidate = rng.choice(all_items)
        while candidate in seen_items:
            candidate = rng.choice(all_items)
        negative_items.append(candidate)
    return negative_items


def get_recommender_implementation(config: dict, backbone_name: str) -> str | None:
    """返回写入检查点的骨干实现版本标识。"""

    if backbone_name == "design":
        return str(config.get("model", {}).get("implementation", ""))
    return None


def get_training_sample_weights(
    stage_cfg_key: str,
    batch: list[tuple[int, int, float]],
) -> list[float]:
    """目标交互等权；影子交互保留由Top-K排名产生的权重。"""

    if stage_cfg_key == "target":
        return [1.0] * len(batch)
    return [float(entry[2]) for entry in batch]


def get_target_defense_trainer_class(defense_mode: str):
    """训练期只分派 SAL；发布后处理防御使用标准目标训练。"""
    if defense_mode == "sal":
        return SALTargetTrainer
    raise ValueError("Unsupported target-training defense")


def _log_training_message(logger: logging.Logger | None, message: str) -> None:
    """统一把训练消息写入logger或标准输出。"""

    if logger is not None:
        logger.info(message)
    else:
        print(message)


def train_recommender(
    config: dict,
    dataset_bundle: DatasetBundle,
    interactions: list[tuple[int, int, float]],
    social_edges: list[tuple[int, int]],
    output_dir: str,
    stage_cfg_key: str,
    resume: bool,
    logger: logging.Logger | None = None,
    *,
    early_stopping_factory: Callable[[dict | None], Any] | None = None,
    negative_sampling_history: dict[int, set[int]] | None = None,
) -> EmbeddingBundle:
    """训练目标/影子推荐器并保存模型、embedding和元数据。

    防御只允许出现在target阶段；标准路径使用BPR和推荐验证早停。默认负采样只看
    训练交互；Ours/SMIA可显式传入完整公开Top-K排除历史和独立影子早停器。

    Args:
        config: 已合并的完整实验配置。
        dataset_bundle: 用户/物品规模与标准数据路径清单。
        interactions: 当前阶段训练交互；目标等权，影子保留排名权重。
        social_edges: 当前阶段可见社交边。
        output_dir: 本阶段独立产物目录。
        stage_cfg_key: ``target`` 或 ``shadow``。
        resume: 是否从兼容检查点继续。
        logger: 可选训练日志器。
        early_stopping_factory: 公开Top-K影子专用工厂，接收续跑检查点；不传时沿用公共逻辑。
        negative_sampling_history: 可选公开交互排除集，不传时只排除当前训练交互。

    Returns:
        指向最终检查点、融合/分支 embedding 和元数据的 ``EmbeddingBundle``。

    Raises:
        ValueError: 骨干、防御或 resume 检查点与当前配置不兼容。
    """

    # SAL 保留专用训练器；轻量 baseline 复用下方标准循环，影子训练不加防御。
    target_defense = is_target_defense_enabled(config, stage_cfg_key)
    defense_mode = get_defense_mode(config)
    baseline_active = target_defense and defense_mode in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"}
    if target_defense and not baseline_active:
        backbone_name = get_stage_backbone_name(config, stage_cfg_key)
        model = create_recommender_model(
            config=config,
            dataset_bundle=dataset_bundle,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            stage_cfg_key=stage_cfg_key,
        )
        defense_mode = get_defense_mode(config)
        trainer_cls = get_target_defense_trainer_class(defense_mode)
        trainer = trainer_cls(
            model=model,
            config=config,
            dataset_bundle=dataset_bundle,
            interactions=interactions,
            social_edges=social_edges,
            output_dir=output_dir,
            backbone_name=backbone_name,
            resume=resume,
            logger=logger,
        )
        return trainer.train()

    if baseline_active:
        from train.target_graph import load_target_social_graph

        graph = load_target_social_graph(config, dataset_bundle)
        if social_edges != graph.edges:
            raise ValueError("Training graph differs from the frozen baseline graph")
        config["target"].update(graph.metadata())

    # 2. 创建标准推荐器、优化器以及可恢复检查点。
    stage_cfg = config[stage_cfg_key]
    checkpoint_path = str(Path(output_dir) / "model.ckpt")
    user_embedding_path = str(Path(output_dir) / "user_embeddings.pt")
    item_embedding_path = str(Path(output_dir) / "item_embeddings.pt")
    social_user_embedding_path = str(Path(output_dir) / "social_user_embeddings.pt")
    behavior_user_embedding_path = str(Path(output_dir) / "behavior_user_embeddings.pt")
    smia_feature_embedding_path = str(Path(output_dir) / "smia_raw_auxiliary_embeddings.pt")
    metadata_path = str(Path(output_dir) / "metadata.json")
    bundle_path = str(Path(output_dir) / "embedding_bundle.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = get_stage_backbone_name(config, stage_cfg_key)
    model = create_recommender_model(config, dataset_bundle, device, stage_cfg_key)
    optimizer = torch.optim.Adam(model.parameters(), lr=stage_cfg["lr"])
    regularizer = None
    regularizer_weight = 0.0
    alignment_regularizer = None
    alignment_history = []
    if baseline_active and defense_mode == "nonfriend_mean":
        from defend.nonfriend_mean import NonfriendMeanRegularizer, load_samples

        samples, _ = load_samples(config, dataset_bundle, Path(output_dir) / "nonfriend_mean")
        regularizer = NonfriendMeanRegularizer(samples).to(device)
        regularizer_weight = float(config["defense"].get("lambda_nonfriend", 0.1))
        _log_training_message(logger, f"[nonfriend_mean] weight={regularizer_weight} "
                              f"applicable_users={int(regularizer.applicable.sum())} gradients=both_sides")
    if baseline_active and defense_mode == "similar_nonfriend":
        from defend.similar_nonfriend import SimilarNonfriendRegularizer, load_neighbors

        neighbors, _ = load_neighbors(config, dataset_bundle, Path(output_dir) / "similar_nonfriend")
        cfg = config["defense"]
        alignment_regularizer = SimilarNonfriendRegularizer(neighbors, int(config["seed"]), cfg.get("warmup_epochs", 5))
        regularizer_weight = float(cfg.get("lambda_sim", 0.1))
        alignment_diagnostics = Path(output_dir) / "similar_nonfriend/training_diagnostics.json"
        if resume and alignment_diagnostics.is_file():
            alignment_history = read_json(alignment_diagnostics)["epochs"]
        _log_training_message(logger, f"[similar_nonfriend] weight={regularizer_weight} "
                              f"warmup_epochs={alignment_regularizer.warmup_epochs} "
                              f"applicable_users={int((alignment_regularizer.counts > 0).sum())} gradients=both_sides")
    start_epoch = 0
    resume_checkpoint = None

    # 3. resume时恢复模型、优化器和推荐早停状态，从下一个epoch继续。
    if resume and Path(checkpoint_path).exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=str(device))
        # 即使绕过统一入口直接续跑，也不能把其他图、采样或权重的模型混入。
        if baseline_active or checkpoint.get("target_defense_contract") is not None:
            expected_contract = stage_cfg.get("target_defense_contract") if baseline_active else None
            if checkpoint.get("target_defense_contract") != expected_contract:
                raise ValueError("Target baseline checkpoint/configuration mismatch")
        validate_recommender_checkpoint(
            checkpoint,
            backbone_name,
            get_recommender_implementation(config, backbone_name),
        )
        expected_topk_sha256 = str(stage_cfg.get("source_topk_sha256", ""))
        if expected_topk_sha256 and checkpoint.get("source_topk_sha256") != expected_topk_sha256:
            raise ValueError("Shadow recommender checkpoint belongs to a different target Top-K")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        resume_checkpoint = checkpoint
    terminal_checkpoint = resume_checkpoint
    #把交互和社交边转成稀疏矩阵
    user_to_item, item_to_user, social_matrix = build_recommender_matrices(
        backbone_name,
        dataset_bundle.num_users,
        dataset_bundle.num_items,
        interactions,
        social_edges,
        device=device,
    )
    interaction_history = (
        build_interaction_history(interactions)
        if negative_sampling_history is None else negative_sampling_history
    )
    rng = random.Random(config["seed"])
    batch_size = stage_cfg["batch_size"]
    num_batches_total = (len(interactions) + batch_size - 1) // batch_size
    if early_stopping_factory is not None:
        # Ours/SMIA显式传入此工厂，验证数据均不得借用目标推荐器真实验证交互。
        if stage_cfg_key != "shadow":
            raise ValueError("Custom shadow early stopping is only valid for the shadow stage")
        early_stopping = early_stopping_factory(resume_checkpoint)
        early_stopping.restore_training_state(rng, interactions)
    else:
        early_stopping = build_early_stopping_controller(
            config=config,
            stage_cfg_key=stage_cfg_key,
            dataset_bundle=dataset_bundle,
            train_interactions=interactions,
            seed=int(config["seed"]),
            existing_checkpoint=resume_checkpoint,
            log=lambda message: _log_training_message(logger, message),
        )

    # 作者协议已早停时只补齐最佳模型导出，不在resume后多训练一轮。
    end_epoch = start_epoch if early_stopping_factory is not None and early_stopping.stopped_early else stage_cfg["epochs"]
    for epoch in range(start_epoch, end_epoch):
        rng.shuffle(interactions)
        epoch_loss = 0.0
        epoch_rec_loss = 0.0
        epoch_nonfriend_loss = 0.0
        epoch_alignment_loss = 0.0
        alignment_pairs = 0
        alignment_batches = 0
        num_batches = 0
        model.train()
        batch_offsets = range(0, len(interactions), batch_size)
        batch_progress = progress(
            batch_offsets,
            total=num_batches_total,
            desc=f"{stage_cfg_key} epoch {epoch + 1}/{stage_cfg['epochs']}",
            leave=False,
        )
        for offset in batch_progress:
            batch = interactions[offset : offset + batch_size]
            user_ids = [entry[0] for entry in batch]
            pos_item_ids = [entry[1] for entry in batch]
            sample_weights = get_training_sample_weights(stage_cfg_key, batch)
            neg_item_ids = sample_negative_items(
                user_ids,
                interaction_history=interaction_history,
                num_items=dataset_bundle.num_items,
                rng=rng,
            )

            embedding_state = model.compute_all_embeddings_with_state(
                user_to_item,
                item_to_user,
                social_matrix,
            )
            loss = model.recommendation_loss(
                embedding_state=embedding_state,
                user_ids=torch.tensor(user_ids, dtype=torch.long, device=device),
                pos_item_ids=torch.tensor(pos_item_ids, dtype=torch.long, device=device),
                neg_item_ids=torch.tensor(neg_item_ids, dtype=torch.long, device=device),
                sample_weights=torch.tensor(sample_weights, dtype=torch.float32, device=device),
            )
            if regularizer is not None:
                epoch_rec_loss += float(loss.item())
                # 权重为零时不增加运算或梯度路径，严格保留 No Defense 的数值更新。
                if regularizer_weight > 0.0:
                    nonfriend_loss = regularizer(embedding_state["user_repr"])
                    epoch_nonfriend_loss += float(nonfriend_loss.item())
                    loss = loss + regularizer_weight * nonfriend_loss
            if alignment_regularizer is not None:
                epoch_rec_loss += float(loss.item())
                # 使用从1开始的绝对轮次：第5轮仍关闭，第6轮开始独立随机配对。
                alignment_loss, pair_count = alignment_regularizer(
                    embedding_state["user_repr"], user_ids, epoch=epoch + 1,
                    batch_index=offset // batch_size, weight=regularizer_weight)
                if alignment_loss is not None:
                    epoch_alignment_loss += float(alignment_loss.item())
                    alignment_pairs += pair_count
                    alignment_batches += 1
                    loss = loss + regularizer_weight * alignment_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            num_batches += 1
            batch_progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = epoch_loss / max(1, num_batches)
        validation_metrics: dict[str, float] = {}
        validation_score = None
        validation_improved = False
        stop_flag = False
        if early_stopping is not None and early_stopping.should_validate(epoch):
            validation_metrics = early_stopping.evaluate(
                model=model,
                user_to_item=user_to_item,
                item_to_user=item_to_user,
                social_matrix=social_matrix,
                device=device,
            )
        # 目标推荐器仍只在真实验证轮更新；两种影子均按作者语义逐轮计数。
        if early_stopping is not None and (
            validation_metrics or getattr(early_stopping, "update_every_epoch", False)
        ):
            fresh_validation = bool(validation_metrics)
            if not fresh_validation:
                validation_metrics = dict(early_stopping.last_metrics)
            validation_score, validation_improved, stop_flag = early_stopping.update(
                epoch=epoch,
                metrics=validation_metrics,
                model=model,
            )
            _log_training_message(
                logger,
                "[early-stopping] "
                f"epoch {epoch + 1} score={validation_score:.6f} "
                f"HR@5={validation_metrics['hr_at_5']:.4f} HR@10={validation_metrics['hr_at_10']:.4f} "
                f"NDCG@5={validation_metrics['ndcg_at_5']:.4f} "
                f"NDCG@10={validation_metrics['ndcg_at_10']:.4f} "
                f"improved={validation_improved} "
                f"bad_count={early_stopping.bad_count}/{early_stopping.settings.patience}",
            )
            if early_stopping_factory is not None and not fresh_validation:
                _log_training_message(logger, f"[{early_stopping.log_prefix}] Reused previous validation metrics for author-style epoch counting.")

        checkpoint_payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "backbone": backbone_name,
            "model_implementation": getattr(model, "implementation", None),
            "defense_enabled": baseline_active,
            "config": config,
            "source_topk_sha256": str(stage_cfg.get("source_topk_sha256", "")),
        }
        for graph_key in (
            "target_social_graph_protocol",
            "target_social_graph_sha256",
            "num_target_social_edges",
            "attacker_observed_graph_sha256",
            "target_defense_contract",
        ):
            if graph_key in stage_cfg:
                checkpoint_payload[graph_key] = stage_cfg[graph_key]
        if early_stopping is not None:
            if early_stopping_factory is not None:
                early_stopping.capture_training_state(rng, interactions)
                checkpoint_payload["average_loss"] = average_loss
            checkpoint_payload.update(early_stopping.checkpoint_payload())
        terminal_checkpoint = checkpoint_payload
        save_checkpoint(
            checkpoint_path,
            checkpoint_payload,
        )
        metadata_payload = {
            "stage": stage_cfg_key,
            "backbone": backbone_name,
            "model_implementation": getattr(model, "implementation", None),
            "defense_enabled": baseline_active,
            "epoch": epoch,
            "average_loss": average_loss,
            "source_topk_sha256": str(stage_cfg.get("source_topk_sha256", "")),
        }
        for graph_key in (
            "target_social_graph_protocol",
            "target_social_graph_sha256",
            "num_target_social_edges",
            "attacker_observed_graph_sha256",
            "target_defense_contract",
        ):
            if graph_key in stage_cfg:
                metadata_payload[graph_key] = stage_cfg[graph_key]
        if validation_metrics:
            metadata_payload["validation"] = validation_metrics
            metadata_payload["validation_score"] = validation_score
            metadata_payload["validation_improved"] = validation_improved
        if early_stopping is not None:
            metadata_payload.update(early_stopping.metadata_payload())
        if regularizer is not None:
            # 单独记录原推荐损失和未加权的正则损失，避免只看总损失误判强度。
            metadata_payload["nonfriend_mean"] = dict(
                recommendation_loss=epoch_rec_loss / max(1, num_batches),
                regularizer_loss=epoch_nonfriend_loss / max(1, num_batches),
                regularizer_computed=regularizer_weight > 0.0,
                weight=regularizer_weight, gradients="both_sides", representation="final_fused")
            _log_training_message(logger, f"[nonfriend_mean] {metadata_payload['nonfriend_mean']}")
        if alignment_regularizer is not None:
            # 单独保存逐轮诊断，不给固定12列汇总增加字段，也不覆盖历史实验。
            diagnostic = dict(epoch=epoch + 1, recommendation_loss=epoch_rec_loss / max(1, num_batches),
                regularizer_loss=epoch_alignment_loss / max(1, num_batches),
                enabled=regularizer_weight > 0 and epoch + 1 > alignment_regularizer.warmup_epochs,
                regularizer_computed=alignment_batches > 0, effective_pairs=alignment_pairs,
                regularized_batches=alignment_batches, weight=regularizer_weight,
                warmup_epochs=alignment_regularizer.warmup_epochs, gradients="both_sides", representation="final_fused")
            metadata_payload["similar_nonfriend"] = diagnostic
            alignment_history = [entry for entry in alignment_history if entry["epoch"] < epoch + 1]
            alignment_history.append(diagnostic)
            write_json(alignment_diagnostics, {"epochs": alignment_history})
            _log_training_message(logger, f"[similar_nonfriend] {diagnostic}")
        write_json(
            metadata_path,
            metadata_payload,
        )
        _log_training_message(
            logger,
            f"[{stage_cfg_key}] epoch {epoch + 1}/{stage_cfg['epochs']} average_loss={average_loss:.6f}",
        )
        if stop_flag:
            _log_training_message(
                logger,
                f"[early-stopping] Stop at epoch {epoch + 1}; best epoch is {early_stopping.best_epoch + 1}.",
            )
            break

    if early_stopping is not None and early_stopping.load_best_model(model):
        _log_training_message(logger, f"[early-stopping] Loaded best model from epoch {early_stopping.best_epoch + 1}.")
    if early_stopping_factory is not None:
        # 可能在保存已早停检查点后、写JSON前中断；resume即使零次优化也要重建元数据。
        write_json(metadata_path, {
            "stage": stage_cfg_key, "backbone": backbone_name,
            "model_implementation": getattr(model, "implementation", None), "defense_enabled": False,
            "epoch": terminal_checkpoint["epoch"], "average_loss": terminal_checkpoint["average_loss"],
            "source_topk_sha256": str(stage_cfg.get("source_topk_sha256", "")),
            "validation": dict(early_stopping.last_metrics),
            **early_stopping.metadata_payload(),
        })
        # 无论正常达到上限、触发早停还是补齐续跑产物，都清楚报告最终选择依据。
        _log_training_message(
            logger,
            f"[{early_stopping.log_prefix}] Finished at epoch {terminal_checkpoint['epoch'] + 1}/{stage_cfg['epochs']}; "
            f"stopped_early={early_stopping.stopped_early}; selected epoch={early_stopping.best_epoch + 1}; "
            f"best HR@5+HR@10={early_stopping.best_score:.6f}; "
            f"HR@5={early_stopping.best_metrics['hr_at_5']:.6f}; "
            f"HR@10={early_stopping.best_metrics['hr_at_10']:.6f}.",
        )
    model.eval()
    with torch.no_grad():
        embedding_state = model.compute_all_embeddings_with_state(
            user_to_item,
            item_to_user,
            social_matrix,
        )
        user_repr = embedding_state["user_repr"]
        item_repr = embedding_state["item_repr"]
    torch.save(user_repr.cpu(), user_embedding_path)
    torch.save(item_repr.cpu(), item_embedding_path)
    torch.save(embedding_state["social_user_repr"].cpu(), social_user_embedding_path)
    torch.save(embedding_state["behavior_user_repr"].cpu(), behavior_user_embedding_path)
    # SMIA基线使用DESIGN四张原始辅助参数表，而非上面的传播后表示。
    if hasattr(model, "export_smia_raw_auxiliary_embeddings"):
        torch.save(model.export_smia_raw_auxiliary_embeddings(), smia_feature_embedding_path)
    else:
        smia_feature_embedding_path = ""

    embedding_bundle = EmbeddingBundle(
        checkpoint_path=checkpoint_path,
        user_embedding_path=user_embedding_path,
        item_embedding_path=item_embedding_path,
        metadata_path=metadata_path,
        social_user_embedding_path=social_user_embedding_path,
        behavior_user_embedding_path=behavior_user_embedding_path,
        smia_feature_embedding_path=smia_feature_embedding_path,
        source_topk_sha256=str(stage_cfg.get("source_topk_sha256", "")),
    )
    save_bundle(bundle_path, embedding_bundle)
    return embedding_bundle


def load_recommender_for_inference(
    config: dict,
    dataset_bundle: DatasetBundle,
    checkpoint_path: str,
    interactions: list[tuple[int, int, float]],
    social_edges: list[tuple[int, int]],
    stage_cfg_key: str,
) -> tuple[GraphRecommender, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """恢复已训练推荐器并重建同一图矩阵，供 Top-K 或推荐评估使用。

    Args:
        config: 完整实验配置。
        dataset_bundle: 标准数据清单。
        checkpoint_path: Stage 1/2 推荐器检查点。
        interactions: 与训练阶段一致的交互。
        social_edges: 与训练阶段一致的边；目标默认真实图、Jaccard 为重构图，影子为 observed 图。
        stage_cfg_key: ``target`` 或 ``shadow``。

    Returns:
        ``(模型, U→I矩阵, I→U矩阵, 社交矩阵, 设备)``。

    Raises:
        ValueError: 检查点骨干、模型实现或受审计防御身份不兼容。
    """

    # 1. 按当前阶段骨干创建与训练时相同的空模型。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = get_stage_backbone_name(config, stage_cfg_key)
    model = create_recommender_model(config, dataset_bundle, device, stage_cfg_key)
    checkpoint = load_checkpoint(checkpoint_path, map_location=str(device))
    if stage_cfg_key == "target" and (
        get_defense_mode(config) in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"}
        or checkpoint.get("target_defense_contract") is not None
    ):
        # 直接调用推理接口同样校验防御身份；不依赖调用者是否已做阶段审计。
        from train.target_graph import load_target_social_graph, validate_target_checkpoint_graph

        graph = load_target_social_graph(config, dataset_bundle)
        validate_target_checkpoint_graph(checkpoint_path, graph)
        if social_edges != graph.edges:
            raise ValueError("Inference graph differs from the baseline training graph")
    # 骨干与实现沿用公共检查器；新 baseline 的图及损失身份已在上方单独校验。
    validate_recommender_checkpoint(
        checkpoint, backbone_name, get_recommender_implementation(config, backbone_name))
    # 3. 目标推荐器优先加载验证集最佳参数；无早停阶段回退到最后参数。
    selected_state = checkpoint.get("selected_model_state", checkpoint["model_state"])
    model.load_state_dict(selected_state)
    model.eval()
    # 4. 从同一训练交互和同一阶段社交图重建传播矩阵，供 Top-K/评估使用。
    user_to_item, item_to_user, social_matrix = build_recommender_matrices(
        backbone_name,
        dataset_bundle.num_users,
        dataset_bundle.num_items,
        interactions,
        social_edges,
        device=device,
    )
    return model, user_to_item, item_to_user, social_matrix, device
