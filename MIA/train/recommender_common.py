
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Callable, Protocol

import torch

from data.bundle import DatasetBundle, EmbeddingBundle, load_bundle, save_bundle
from data.dataset import build_interaction_history
from data.io import write_json
from defend.common import (
    SMIA_TRAINING_BASELINES, get_defense_mode, is_target_defense_enabled,
)
from defend.sal import SALTargetTrainer
from defend.training_baselines import (
    capture_training_state, er_loss, evaluation_user_repr, perturb_batch_gradients,
    restore_training_state,
)
from models.design import DESIGN_IMPLEMENTATION, DESIGNRecommender
from models.diffnetpp import DiffNetPPRecommender
from train.early_stopping import build_early_stopping_controller
from utils.checkpoint import load_checkpoint, save_checkpoint, validate_recommender_checkpoint
from utils.progress import progress
from utils.sparse import build_recommender_matrices


def load_dataset_bundle(bundle_path: str) -> DatasetBundle:

    return load_bundle(bundle_path, DatasetBundle)  # type: ignore[return-value]


class GraphRecommender(Protocol):

    def compute_all_embeddings(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        ...

    def compute_all_embeddings_with_state(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        ...

    def recommendation_loss(
        self,
        embedding_state: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:

        ...

    def full_sort_scores(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
    ) -> torch.Tensor:

        ...


def get_stage_backbone_name(config: dict, stage_cfg_key: str) -> str:

    recommender_cfg = config.get("recommender", {})
    if stage_cfg_key == "target":
        return str(recommender_cfg.get("target_backbone", "design")).lower()
    if stage_cfg_key == "shadow":
        return str(recommender_cfg.get("shadow_backbone", "design")).lower()
    raise ValueError(f"Unsupported recommender stage key: {stage_cfg_key!r}")


def create_design_model(config: dict, dataset_bundle: DatasetBundle, device: torch.device) -> DESIGNRecommender:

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

    if backbone_name == "design":
        return str(config.get("model", {}).get("implementation", ""))
    return None


def get_training_sample_weights(
    stage_cfg_key: str,
    batch: list[tuple[int, int, float]],
) -> list[float]:

    if stage_cfg_key == "target":
        return [1.0] * len(batch)
    return [float(entry[2]) for entry in batch]


def get_target_defense_trainer_class(defense_mode: str):
    if defense_mode == "sal":
        return SALTargetTrainer
    raise ValueError("Unsupported target-training defense")


def _log_training_message(logger: logging.Logger | None, message: str) -> None:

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


    target_defense = is_target_defense_enabled(config, stage_cfg_key)
    defense_mode = get_defense_mode(config)
    baseline_active = target_defense and defense_mode in SMIA_TRAINING_BASELINES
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
    start_epoch = 0
    resume_checkpoint = None

    if resume and Path(checkpoint_path).exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=str(device))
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
    matrices = (user_to_item, item_to_user, social_matrix)
    previous_er = None
    er_weight = 0.0
    noise_generator = None
    if baseline_active:
        params = stage_cfg["target_defense_contract"]["parameters"]
        if defense_mode == "er":
            er_weight = params["lambda_er"]
        else:
            noise_generator = torch.Generator(device=device).manual_seed(int(config["seed"]))
        if resume_checkpoint is not None:
            state = resume_checkpoint.get("smia_baseline_state")
            if not isinstance(state, dict):
                raise ValueError("Target baseline checkpoint lacks training state")
            restore_training_state(state, rng, interactions)
            if er_weight > 0.0:
                previous_er = state["er_snapshot"].to(device)
                if previous_er.shape != (dataset_bundle.num_users, config["model"]["embedding_dim"]):
                    raise ValueError("ER checkpoint snapshot has an incompatible shape")
            if noise_generator is not None:
                noise_generator.set_state(state["noise_rng_state"].cpu())
    batch_size = stage_cfg["batch_size"]
    num_batches_total = (len(interactions) + batch_size - 1) // batch_size
    if early_stopping_factory is not None:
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

    end_epoch = start_epoch if early_stopping_factory is not None and early_stopping.stopped_early else stage_cfg["epochs"]
    if baseline_active and early_stopping is not None and resume_checkpoint is not None:
        if resume_checkpoint.get("best_validation", {}).get("stopped_early"):
            early_stopping.stopped_early = True
            end_epoch = start_epoch
    for epoch in range(start_epoch, end_epoch):
        rng.shuffle(interactions)
        epoch_loss = 0.0
        epoch_rec_loss = 0.0
        epoch_er_loss = 0.0
        num_batches = 0
        model.train()
        epoch_er_snapshot = None
        if er_weight > 0.0:
            with torch.no_grad():
                epoch_er_snapshot = evaluation_user_repr(model, matrices).detach().clone()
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
            if baseline_active and defense_mode == "er":
                epoch_rec_loss += float(loss.detach())
                if previous_er is not None:
                    current_er = (embedding_state["user_repr"] if backbone_name == "design"
                                  else evaluation_user_repr(model, matrices))
                    er = er_loss(current_er, previous_er, torch.as_tensor(user_ids, device=device))
                    epoch_er_loss += float(er.detach())
                    loss = loss + er_weight * er
            optimizer.zero_grad()
            loss.backward()
            if noise_generator is not None:
                perturb_batch_gradients(model, **params, batch_size=len(batch), generator=noise_generator)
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
        if not baseline_active:
            save_checkpoint(checkpoint_path, checkpoint_payload)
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
        if baseline_active:
            if defense_mode == "er":
                metadata_payload["er"] = {
                    "recommendation_loss": epoch_rec_loss / max(1, num_batches),
                    "regularizer_loss": epoch_er_loss / max(1, num_batches),
                    "regularizer_computed": previous_er is not None,
                }
                previous_er = epoch_er_snapshot
                _log_training_message(logger, f"[er] {metadata_payload['er']}")
            state = capture_training_state(rng, interactions)
            if epoch_er_snapshot is not None:
                state["er_snapshot"] = epoch_er_snapshot.cpu()
            if noise_generator is not None:
                state["noise_rng_state"] = noise_generator.get_state()
            state["epoch_metadata"] = metadata_payload
            checkpoint_payload["smia_baseline_state"] = state
            pending_checkpoint = Path(checkpoint_path).with_suffix(".tmp")
            save_checkpoint(str(pending_checkpoint), checkpoint_payload)
            pending_checkpoint.replace(checkpoint_path)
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

    if baseline_active and resume_checkpoint is not None and terminal_checkpoint is resume_checkpoint:
        write_json(metadata_path, resume_checkpoint["smia_baseline_state"]["epoch_metadata"])
    if early_stopping is not None and early_stopping.load_best_model(model):
        _log_training_message(logger, f"[early-stopping] Loaded best model from epoch {early_stopping.best_epoch + 1}.")
    if early_stopping_factory is not None:
        write_json(metadata_path, {
            "stage": stage_cfg_key, "backbone": backbone_name,
            "model_implementation": getattr(model, "implementation", None), "defense_enabled": False,
            "epoch": terminal_checkpoint["epoch"], "average_loss": terminal_checkpoint["average_loss"],
            "source_topk_sha256": str(stage_cfg.get("source_topk_sha256", "")),
            "validation": dict(early_stopping.last_metrics),
            **early_stopping.metadata_payload(),
        })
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


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = get_stage_backbone_name(config, stage_cfg_key)
    model = create_recommender_model(config, dataset_bundle, device, stage_cfg_key)
    checkpoint = load_checkpoint(checkpoint_path, map_location=str(device))
    if stage_cfg_key == "target" and (
        get_defense_mode(config) in SMIA_TRAINING_BASELINES
        or checkpoint.get("target_defense_contract") is not None
    ):
        from train.target_graph import load_target_social_graph, validate_target_checkpoint_graph

        graph = load_target_social_graph(config, dataset_bundle)
        validate_target_checkpoint_graph(checkpoint_path, graph)
        if social_edges != graph.edges:
            raise ValueError("Inference graph differs from the baseline training graph")
    validate_recommender_checkpoint(
        checkpoint, backbone_name, get_recommender_implementation(config, backbone_name))
    selected_state = checkpoint.get("selected_model_state", checkpoint["model_state"])
    model.load_state_dict(selected_state)
    model.eval()
    user_to_item, item_to_user, social_matrix = build_recommender_matrices(
        backbone_name,
        dataset_bundle.num_users,
        dataset_bundle.num_items,
        interactions,
        social_edges,
        device=device,
    )
    return model, user_to_item, item_to_user, social_matrix, device
