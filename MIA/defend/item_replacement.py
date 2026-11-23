"""item_replacement：基于有符号连边概率差的逐次同槽替换。

学生只用原始 Top-50 训练，发布时用原始推荐分数筛选并贪心选择换入项。
全目录发布与固定 1+999 评价共用同一核心，评价正例和外部攻击信息不进入防御。
"""
from __future__ import annotations
import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from attacks.features import build_pair_features
from data.io import canonical_edge, read_interactions_csv, read_social_edges_csv, read_topk_csv
from data.dataset import build_interaction_history
from data.splits import sample_non_edges
from models.mlp import AttackMLP
from train.target_graph import sha256_file
from utils.metrics import binary_classification_metrics

IMPLEMENTATION = "item_replacement_positive_mask_raw_scores_v8"
PROTOCOL = "signed_friend_nonfriend_mean_gap_v1"
TRAINING = dict(hidden_dims=[128,64],dropout=.1,lr=.001,weight_decay=0.,
                batch_size=512,max_epochs=200,patience=10,
                distillation_weight=1.,temperature=1.)

def _save(payload: Any, path: Path) -> None:
    """原子写入单个缓存，避免中断留下貌似完整的检查点。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _require(payload: dict, expected: dict, path: Path) -> None:
    """只允许复用绑定相同来源、配置和候选空间的产物。"""
    mismatched = [key for key, value in expected.items() if payload.get(key) != value]
    if mismatched:
        raise ValueError(f"Distilled-risk artifact mismatch at {path}: {mismatched}")


def _tensor_hash(*values: torch.Tensor) -> str:
    """对张量内容、类型和形状一起哈希，区分全目录与采样列表。"""
    digest = hashlib.sha256()
    for value in values:
        value = value.detach().cpu().contiguous()
        digest.update(f"{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def compute_rank_weights(length: int) -> torch.Tensor:
    """在归一化排名上做 softmax；首尾权重比为 e，避免尾部权重近乎为零。"""
    if length <= 1:
        raise ValueError("Top-L must contain at least two items")
    return torch.softmax(-torch.arange(length, dtype=torch.float32) / (length - 1), dim=0)


def build_list_representations(items: torch.Tensor, embeddings: torch.Tensor,
                               weights: torch.Tensor) -> torch.Tensor:
    """按原始位置权重聚合；不对物品或聚合结果额外做 L2 归一化。"""
    # 分批取物品表示，避免一次展开全部用户的 [U,L,D] 中间张量。
    rows = []
    for batch in items.split(256):
        rows.append((embeddings[batch] * weights.view(1, -1, 1)).sum(dim=1))
    return torch.cat(rows)


def build_private_pair_split(edges: list[tuple[int, int]], num_users: int, seed: int) -> dict:
    """完整私有图正边按 70/15/15 划分，各集合采样互斥、等量的真实非边。"""
    full_edges = set()
    for left, right in edges:
        if not 0 <= left < num_users or not 0 <= right < num_users:
            raise ValueError("Private social edge contains an out-of-range user")
        if left != right:
            full_edges.add(canonical_edge(left, right))
    ordered = sorted(full_edges)
    random.Random(seed).shuffle(ordered)
    train_end, val_count = int(len(ordered) * 0.7), int(len(ordered) * 0.15)
    positives = {"train": ordered[:train_end], "val": ordered[train_end:train_end+val_count],
                 "test": ordered[train_end+val_count:]}
    forbidden = set(full_edges)
    result = {}
    for offset, (name, positive) in enumerate(positives.items(), start=1):
        if not positive:
            raise ValueError("Private graph is too small for non-empty 70/15/15 splits")
        negative = sample_non_edges(num_users, forbidden, len(positive), random.Random(seed + offset))
        if len(negative) != len(positive):
            raise ValueError("Not enough distinct true non-edges for balanced private splits")
        forbidden.update(negative)
        result[name] = {"pairs": torch.tensor(positive + negative, dtype=torch.long),
                        "labels": torch.tensor([1.0]*len(positive) + [0.0]*len(negative))}
    return result


def build_fixed_contexts(edges: list[tuple[int, int]], num_users: int, seed: int) -> dict:
    """所有朋友均保留；逐用户等量无放回采样非朋友，随后冻结复用。"""
    neighbors = [set() for _ in range(num_users)]
    for left, right in edges:
        if not 0 <= left < num_users or not 0 <= right < num_users:
            raise ValueError("Private graph contains an out-of-range user")
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    friends, nonfriends = [], []
    for user, adjacent in enumerate(neighbors):
        if num_users-1-len(adjacent) < len(adjacent):
            raise ValueError(f"User {user} has insufficient true nonfriends for equal-size sampling")
        # 稀疏社交图用拒绝采样，避免为每个用户扫描全部用户造成平方级开销。
        rng = random.Random(seed + 1_000_003*(user+1))
        sampled = set()
        while len(sampled) < len(adjacent):
            other = rng.randrange(num_users)
            if other != user and other not in adjacent:
                sampled.add(other)
        friends.append(sorted(adjacent))
        nonfriends.append(sorted(sampled))
    return {"friends": friends, "nonfriends": nonfriends}


@torch.no_grad()
def _pair_logits(model: nn.Module, representations: torch.Tensor, pairs: torch.Tensor,
                 batch_size: int) -> torch.Tensor:
    """固定 canonical 用户对顺序批量预测，不启用 Dropout 或梯度。"""
    model.eval()
    outputs = []
    for batch in pairs.split(batch_size):
        batch = batch.to(representations.device)
        outputs.append(model(build_pair_features(representations[batch[:, 0]], representations[batch[:, 1]])).cpu())
    return torch.cat(outputs)


def bernoulli_distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                                temperature: float) -> torch.Tensor:
    """稳定计算 KL(教师 Bernoulli || 学生 Bernoulli)，并乘温度平方。"""
    student = student_logits / temperature
    teacher = teacher_logits.detach() / temperature
    teacher_logs = torch.stack([F.logsigmoid(teacher), F.logsigmoid(-teacher)], dim=-1)
    student_logs = torch.stack([F.logsigmoid(student), F.logsigmoid(-student)], dim=-1)
    return (teacher_logs.exp() * (teacher_logs - student_logs)).sum(dim=-1).mean() * temperature**2


def _train_classifier(*, config: dict, representations: torch.Tensor, splits: dict,
                      path: Path, contract: dict, seed: int, logger: logging.Logger,
                      teacher: nn.Module | None = None,
                      teacher_representations: torch.Tensor | None = None) -> tuple[nn.Module, dict]:
    """训练教师或学生；每轮验证 AUC 选模，测试只在恢复最佳权重后计算。"""
    cfg = config["defense"]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = AttackMLP(representations.shape[1]*4, cfg["hidden_dims"], cfg["dropout"]).to(representations.device)
    if path.is_file():
        cached = torch.load(path, map_location="cpu", weights_only=False)
        _require(cached, contract, path)
        model.load_state_dict(cached["model_state"])
        logger.info("复用已完成的防御端分类器：%s", path.name)
        return model.eval().requires_grad_(False), cached["metrics"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train = splits["train"]
    # 教师固定后，只缓存训练用户对的 logit；验证/测试标签均不进入蒸馏训练。
    teacher_logits = torch.zeros(len(train["pairs"]))
    if teacher is not None:
        teacher.eval().requires_grad_(False)
        teacher_logits = _pair_logits(teacher, teacher_representations, train["pairs"], cfg["batch_size"])
    dataset = TensorDataset(train["pairs"], train["labels"], teacher_logits)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    best_auc, best_epoch, stale, best_state = -math.inf, 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        totals = [0.0, 0.0, 0.0]
        for pairs, labels, soft_logits in loader:
            pairs, labels = pairs.to(representations.device), labels.to(representations.device)
            logits = model(build_pair_features(representations[pairs[:, 0]], representations[pairs[:, 1]]))
            hard = F.binary_cross_entropy_with_logits(logits, labels)
            kd = logits.new_zeros(())
            if teacher is not None:
                kd = bernoulli_distillation_loss(logits, soft_logits.to(logits.device), cfg["temperature"])
            loss = hard + cfg["distillation_weight"] * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for index, value in enumerate((loss, hard, kd)):
                totals[index] += float(value.detach()) * len(labels)
        probabilities = _pair_logits(model, representations, splits["val"]["pairs"], cfg["batch_size"]).sigmoid().tolist()
        validation = binary_classification_metrics(probabilities, splits["val"]["labels"].int().tolist(), 0.5)
        row = {"epoch": epoch, "loss": totals[0]/len(dataset), "bce": totals[1]/len(dataset),
               "kd": totals[2]/len(dataset), "validation_auc": validation["auc"]}
        history.append(row)
        if validation["auc"] > best_auc:
            best_auc, best_epoch, stale = validation["auc"], epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        logger.info("[item_replacement/%s] epoch=%s/%s loss=%.6f bce=%.6f kd=%.6f val_auc=%.6f",
                    path.stem, epoch, cfg["max_epochs"], row["loss"], row["bce"], row["kd"], validation["auc"])
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    metrics = {"best_epoch": best_epoch, "epochs_trained": epoch, "max_epochs": cfg["max_epochs"],
               "stopped_early": epoch < cfg["max_epochs"], "decision_threshold": 0.5,
               "history": history, "training_seconds": time.perf_counter()-started}
    for name in ("val", "test"):
        probabilities = _pair_logits(model, representations, splits[name]["pairs"], cfg["batch_size"]).sigmoid().tolist()
        metrics[name] = binary_classification_metrics(probabilities, splits[name]["labels"].int().tolist(), 0.5)
    _save({**contract, "model_state": best_state, "metrics": metrics}, path)
    return model, metrics


def canonical_pairs(pairs: torch.Tensor) -> torch.Tensor:
    """四部分特征有序，因此训练、验证和Mask均以较小用户ID在左。"""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or bool((pairs < 0).any()):
        raise ValueError("用户对必须是非负整数[B,2]")
    ordered = torch.sort(pairs.long(), dim=1).values
    if bool((ordered[:, 0] == ordered[:, 1]).any()):
        raise ValueError("不允许用户自身关系")
    return ordered


def read_json(path):
    """只读取当前轮明确绑定的 JSON 产物。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """原子保存进度，防止中断后把半个 JSON 当成已完成结果。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def frozen_json(path, value):
    """允许相同协议断点续跑；不同来源和种子不得覆盖同名产物。"""
    if Path(path).exists() and read_json(path) != value:
        raise ValueError(f"已有产物协议不一致，拒绝覆盖：{path}")
    write_json(path, value)


def save_tensor(path, value):
    """张量也采用临时文件再替换，完成标记最后写入。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def parameters(seed, length, defense_config=None):
    """全目录和采样共用原始分数比例门槛与贪心选择规则。"""
    cfg = defense_config or {}
    return dict(L=length, protected_prefix=0, head_budget=10, tail_budget=40,
                eta=cfg.get("eta", .5), quality_rule="raw_score_ratio",
                proposal_count=cfg.get("proposal_count", 100),
                target_selection="positive_initial_mask",
                candidate_selection="greedy_best", seed=seed, objective=PROTOCOL,
                acceptance="same_batch_current_minus_swap_gt_1e-9")


def student_validation(student, representations, split):
    """用固定的原始 Top-50 表示评估学生。"""
    probability = _pair_logits(student, representations, split["pairs"], 2048).sigmoid()
    return binary_classification_metrics(probability.tolist(), split["labels"].int().tolist(), .5)


def train_defender(config, paths, sources, table, output):
    """本种子重新构造私有划分并训练唯一教师、唯一学生，目标嵌入始终冻结。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    output.mkdir(parents=True, exist_ok=True)
    original_top50 = table["item_ids"][:, :50]
    contract = dict(implementation=IMPLEMENTATION, seed=seed, target_sources=sources, training=TRAINING,
                    teacher_seed=seed+101, student_seed=seed+102,
                    student_training_lists="original", original_top50_sha256=_tensor_hash(original_top50),
                    student_source=sha256_file(Path(__file__)),
                    no_external_attack_information_used=True)
    frozen_json(output / "contract.json", contract)
    embeddings = torch.load(paths["items"], map_location="cpu", weights_only=False).detach()
    users = torch.load(paths["users"], map_location="cpu", weights_only=False).detach()
    graph = read_social_edges_csv(str(paths["graph"]))
    split_path = output / "pair_split.pt"
    if split_path.exists():
        saved = torch.load(split_path, map_location="cpu", weights_only=False)
        if saved["contract"] != contract:
            raise ValueError("私有用户对划分不属于本次目标和种子")
        splits = saved["splits"]
    else:
        splits = build_private_pair_split(graph, len(users), seed)
        save_tensor(split_path, dict(contract=contract, splits=splits))
    # 检查三个用户对集合互斥，负例均不属于完整真实私有图。
    seen = set()
    true_edges = {tuple(sorted((u, v))) for u, v in graph if u != v}
    for split in splits.values():
        pairs = [tuple(pair) for pair in split["pairs"].tolist()]
        if len(set(pairs)) != len(pairs) or seen.intersection(pairs):
            raise ValueError("私有划分存在重复/跨集合用户对")
        seen.update(pairs)
        if any(pair in true_edges for pair, label in zip(pairs, split["labels"].tolist()) if label == 0):
            raise ValueError("分类负样本包含真实社交边")
    logger = logging.getLogger(f"teacher_seed{seed}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(output / "teacher.log", encoding="utf-8")
    logger.addHandler(handler)
    teacher_contract = dict(contract=contract, pair_split_sha256=sha256_file(split_path), role="teacher")
    teacher, teacher_metrics = _train_classifier(config={"defense": TRAINING},
        representations=users.to(device), splits=splits, path=output / "teacher.pt",
        contract=teacher_contract, seed=seed+101, logger=logger)
    handler.close()
    logger.removeHandler(handler)
    teacher.eval().requires_grad_(False)
    # 教师刚结束训练时仍可能保留最后一批的旧梯度；清空后才能审计蒸馏阶段无新梯度。
    teacher.zero_grad(set_to_none=True)
    write_json(output / "teacher_diagnostics.json", teacher_metrics)
    weights = compute_rank_weights(50)
    context_path = output / "fixed_context.pt"
    if context_path.exists():
        context = torch.load(context_path, map_location="cpu", weights_only=False)
        if context["contract"] != contract:
            raise ValueError("同伴上下文属于其他种子/目标")
    else:
        context = dict(contract=contract, **build_fixed_contexts(graph, len(users), seed),
            rank_weights=weights, original_global_top50=original_top50.clone(),
            global_representations=build_list_representations(original_top50, embeddings, weights))
        save_tensor(context_path, context)
    item_embeddings = embeddings.to(device, copy=True)
    torch.manual_seed(seed+102)
    torch.cuda.manual_seed_all(seed+102)
    student = AttackMLP(embeddings.shape[1]*4, TRAINING["hidden_dims"], TRAINING["dropout"]).to(device)
    best_path = output / "student_best.pt"
    if best_path.exists():
        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        if saved["contract"] != contract or saved.get("complete") is not True:
            raise ValueError("学生完成缓存协议不一致")
        student.load_state_dict(saved["model_state"])
        metrics = saved["metrics"]
    else:
        # 每个用户只聚合一次原始 Top-50，训练、验证和测试都读取该冻结表示。
        representations = build_list_representations(original_top50.to(device), item_embeddings, weights.to(device))
        train_pairs = canonical_pairs(splits["train"]["pairs"])
        soft = _pair_logits(teacher, users.to(device), train_pairs, 512)
        dataset = TensorDataset(train_pairs, splits["train"]["labels"], soft)
        loader = DataLoader(dataset, batch_size=512, shuffle=True,
                            generator=torch.Generator().manual_seed(seed+102))
        optimizer = torch.optim.Adam(student.parameters(), lr=.001, weight_decay=0.)
        best_auc, best_epoch, stale, best_state = -float("inf"), 0, 0, None
        history, started = [], time.perf_counter()
        for epoch in range(1, 201):
            student.train()
            totals = [0., 0., 0.]
            for pairs, labels, soft_logits in loader:
                pairs = pairs.to(device)
                logits = student(build_pair_features(representations[pairs[:, 0]], representations[pairs[:, 1]]))
                hard = F.binary_cross_entropy_with_logits(logits, labels.to(device))
                kd = bernoulli_distillation_loss(logits, soft_logits.to(device), 1.)
                optimizer.zero_grad(set_to_none=True)
                (hard+kd).backward()
                optimizer.step()
                for index, value in enumerate((hard+kd, hard, kd)):
                    totals[index] += float(value.detach())*len(labels)
            validation = student_validation(student, representations, splits["val"])
            history.append(dict(epoch=epoch, loss=totals[0]/len(dataset), bce=totals[1]/len(dataset),
                                kd=totals[2]/len(dataset), validation_auc=validation["auc"]))
            if validation["auc"] > best_auc:
                best_auc, best_epoch, stale = validation["auc"], epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            else:
                stale += 1
            write_json(output / "student_progress.json", dict(epoch=epoch, best_epoch=best_epoch,
                best_validation_auc=best_auc, stale=stale, history=history))
            print("STUDENT", seed, epoch, "VAL_AUC", validation["auc"], "BEST", best_epoch, flush=True)
            if stale >= 10:
                break
        student.load_state_dict(best_state)
        metrics = dict(best_epoch=best_epoch, epochs_trained=epoch, max_epochs=200,
            student_training_lists=contract["student_training_lists"],
            validation=student_validation(student, representations, splits["val"]),
            test=student_validation(student, representations, splits["test"]), history=history,
            training_seconds=time.perf_counter()-started)
        save_tensor(best_path, dict(contract=contract, complete=True, model_state=best_state, metrics=metrics))
    student.eval().requires_grad_(False)
    if any(p.grad is not None for p in teacher.parameters()) or item_embeddings.requires_grad:
        raise ValueError("冻结教师/成熟嵌入的梯度检查失败")
    if not torch.equal(item_embeddings.cpu(), embeddings):
        raise ValueError("训练修改了成熟物品嵌入")
    write_json(output / "student_diagnostics.json", metrics)
    save_tensor(output / "student_head.pt", dict(contract=contract, model_state=student.state_dict()))
    # 发布阶段只读分类头；清空最后一批梯度并显式冻结，避免后续误建优化图。
    student.zero_grad(set_to_none=True)
    return student, item_embeddings, context


@torch.no_grad()
def global_ranking(config, bundle, paths, sources, output):
    """保留原始Top50，各用户扩展到至多5000个合法未见物品。

扩展部分按 Full 分数降序、ID 升序；与旧探索一样先冻结原始前缀，防止
重新打分的浮点微差改变两种方法共同的原始发布列表。
"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history = build_interaction_history(read_interactions_csv(str(paths["train"])))
    limit = int(config["defense"]["global_length"])
    valid_lengths = torch.tensor([min(limit, bundle.num_items-len(history.get(user, set())))
                                  for user in range(bundle.num_users)], dtype=torch.long)
    if bool((valid_lengths < 50).any()):
        user = int(torch.nonzero(valid_lengths < 50)[0, 0])
        raise ValueError(f"item_replacement要求至少50个合法未见物品；用户{user}仅{int(valid_lengths[user])}个")
    length = int(valid_lengths.max())
    cache = output / "global_ranking.pt"
    contract = dict(implementation=IMPLEMENTATION, seed=config["seed"], sources=sources,
                    max_length=limit, length=length, length_policy="per_user_unseen_capped_v1",
                    valid_lengths_sha256=_tensor_hash(valid_lengths), padding="item_minus_one_score_minus_inf",
                    prefix="same_seed_new_target_original_top50",
                    extension="full_score_desc_item_id_asc_history_masked")
    frozen_json(output / "ranking_contract.json", contract)
    if cache.exists():
        table = torch.load(cache, map_location="cpu", weights_only=False)
        if table["contract"] != contract or not torch.equal(table.get("valid_lengths", torch.empty(0)), valid_lengths):
            raise ValueError("全目录排名缓存依赖不一致")
        return table
    users = torch.load(paths["users"], map_location="cpu", weights_only=False).detach().to(device)
    items = torch.load(paths["items"], map_location="cpu", weights_only=False).detach().to(device)
    if len(items) != bundle.num_items or len(users) != bundle.num_users:
        raise ValueError("目标嵌入数量与数据集不一致")
    published = read_topk_csv(str(paths["original_top50"]))
    ids_rows, score_rows = [], []
    for start in range(0, bundle.num_users, 64):
        batch = torch.arange(start, min(start+64, bundle.num_users), device=device)
        scores = users[batch] @ items.T
        prefix = torch.tensor([published[u] for u in batch.tolist()], device=device)
        prefix_scores = scores.gather(1, prefix)
        for row, user in enumerate(batch.tolist()):
            original = published[user]
            if len(original) != 50 or len(set(original)) != 50 or set(original).intersection(history.get(user, set())):
                raise ValueError(f"用户{user}原始Top50有重复、长度错误或包含训练历史")
            scores[row, list(history.get(user, set()))] = -torch.inf
        scores.scatter_(1, prefix, -torch.inf)
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :length-50]
        extension_scores = scores.gather(1, order)
        # 不同用户长度不同，-1/-inf只用于张量补齐，绝不视为实际候选。
        valid = torch.arange(length-50, device=device)[None] < valid_lengths[batch.cpu()].to(device)[:, None]-50
        ids_rows.append(torch.cat((prefix, order.masked_fill(~valid, -1)), 1).cpu())
        score_rows.append(torch.cat((prefix_scores, extension_scores.masked_fill(~valid, -torch.inf)), 1).cpu().double())
    table = dict(contract=contract, user_ids=torch.arange(bundle.num_users),
                 item_ids=torch.cat(ids_rows), full_scores=torch.cat(score_rows), valid_lengths=valid_lengths)
    valid = torch.arange(length)[None] < valid_lengths[:, None]
    if not torch.isfinite(table["full_scores"][valid]).all():
        raise ValueError("合法候选的推荐分数不是有限值")
    sorted_items = table["item_ids"].sort(1).values
    if bool(((sorted_items.diff(1) <= 0) & (sorted_items[:, 1:] >= 0)).any()):
        raise ValueError("全目录候选出现重复")
    save_tensor(cache, table)
    return table


def defend_scope(seed, scope, table, student, embeddings, context, output, defense_config=None):
    """全目录和1+999使用同一个原始 item_replacement 核心，正例/真实标签不进入核心。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    destination = output / scope
    destination.mkdir(parents=True, exist_ok=True)
    model_path = output / "defender/student_best.pt"
    binding = dict(seed=seed, scope=scope, parameters=parameters(seed, table["item_ids"].shape[1], defense_config),
        ranking_sha256=_tensor_hash(table["user_ids"], table["item_ids"], table["full_scores"], table["valid_lengths"]),
        context_sha256=sha256_file(output / "defender/fixed_context.pt"),
        student_sha256=sha256_file(model_path), core_sha256=sha256_file(Path(__file__)),
        sampled_candidate_sha256=table.get("candidate_sha256"), peers="frozen_original_global_top50")
    frozen_json(destination / "source_binding.json", binding)
    report_path, lists_path = destination / "report.json", destination / "lists.pt"
    if report_path.exists():
        report = read_json(report_path)
        if report.get("complete") is not True or report["binding"] != binding or sha256_file(lists_path) != report["lists_sha256"]:
            raise ValueError("换位完成缓存的来源/列表内容不一致")
        return torch.load(lists_path, map_location="cpu", weights_only=False)["items"]
    result, records, statistics = defend(student=student, users=table["user_ids"],
        items=table["item_ids"], full=table["full_scores"], embeddings=embeddings,
        peers=context["global_representations"].to(device), context=context,
        weights=context["rank_weights"].to(device), parameters=binding["parameters"],
        valid_lengths=table["valid_lengths"], logger_prefix=f"seed{seed}/{scope}")
    save_tensor(lists_path, dict(binding=binding, user_ids=table["user_ids"], items=result))
    write_json(destination / "records.json", records)
    write_json(report_path, dict(complete=True, binding=binding, statistics=statistics,
        lists_sha256=sha256_file(lists_path), records_sha256=sha256_file(destination / "records.json")))
    return result


@torch.no_grad()
def measure_link_score_gap(student, user, states, peers, context):
    """计算每个列表状态的有符号朋友与非朋友连边概率均值差。"""
    friends, nonfriends = context["friends"][user], context["nonfriends"][user]
    if not friends or len(friends) != len(nonfriends):
        raise ValueError("当前用户需要非空且等量的固定朋友/非朋友上下文")
    ids = torch.as_tensor(friends+nonfriends, device=states.device)
    length, n = len(ids), len(friends)
    pieces = []
    for start in range(0, len(states)*length, 8192):
        linear = torch.arange(start, min(start+8192, len(states)*length), device=states.device)
        other_ids = ids[linear % length]
        anchor, other = states[linear//length], peers[other_ids]
        canonical = (user < other_ids)[:, None]
        features = build_pair_features(torch.where(canonical, anchor, other), torch.where(canonical, other, anchor))
        pieces.append(student(features))
    logits = torch.cat(pieces).reshape(len(states), length).double()
    # 两组都用连边概率，包含全部参照用户，保留均值差的符号。
    probabilities = logits.sigmoid()
    mean_friend = probabilities[:, :n].mean(1)
    mean_nonfriend = probabilities[:, n:].mean(1)
    summaries = torch.stack((mean_friend - mean_nonfriend, mean_friend, mean_nonfriend), dim=1)
    values = summaries.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("连边概率均值差不是有限值")
    # 产物中的 J 字段表示当前协议下的 G_u，协议版本区分历史 KL。
    return {"J": values[:, 0], "mean_q_friend": values[:, 1], "mean_q_nonfriend": values[:, 2]}


@torch.no_grad()
def defend(*, student, items, users, full, embeddings, peers, context, weights,
           parameters, logger_prefix="item_replacement", measure=measure_link_score_gap, valid_lengths=None):
    """只尝试替换正归因槽位，并用实际同槽插入的风险改善决定是否换位。"""
    length = int(parameters["L"])
    prefix, head_budget, tail_budget = parameters["protected_prefix"], parameters["head_budget"], parameters["tail_budget"]
    eta = parameters["eta"]
    if items.shape != full.shape or items.shape != (len(users), length) or len(weights) != 50 or length < 50:
        raise ValueError("列表、分数、用户或50项权重不对齐")
    # 采样评价不传此参数时，仍使用完整1000项；全目录按行截去补齐部分。
    valid_lengths = (torch.full((len(users),), length, dtype=torch.long) if valid_lengths is None
                     else valid_lengths.detach().cpu())
    if valid_lengths.shape != (len(users),) or valid_lengths.dtype != torch.long or bool(((valid_lengths < 50) | (valid_lengths > length)).any()):
        raise ValueError("每位用户的有效窗口长度必须为至少50且不超过张量宽度的整数")
    if not 0 <= prefix <= 10 or not 0 <= head_budget <= 10-prefix or not 0 <= tail_budget <= 40:
        raise ValueError("保护前缀或头尾预算无效")
    student.eval()
    results, records, user_stats, all_risks = [], [], [], []
    failures = {"no_quality_candidate": 0, "no_actual_improvement": 0, "head_budget_reached": 0}
    started = time.perf_counter()
    for row, user in enumerate(users.tolist()):
        row_length = int(valid_lengths[row])
        original = items[row, :50].tolist()
        has_friends = bool(context["friends"][user])
        if not has_friends or row_length == 50:
            # 只有原始 Top-50 时无需计算 Mask 或尝试替换。
            results.append(original)
            user_stats.append(dict(user_id=user, applicable=False, replacements=0, head_replacements=0,
                tail_replacements=0, rollback=False, skip_reason="no_candidate" if has_friends else "no_friends"))
            continue
        output, local = original.copy(), []
        # 保持原升序与边界等号，等价地用布尔可用集合加速候选筛选。
        available=np.ones(row_length,dtype=bool); available[:50]=False
        heads = tails = 0
        # 直接使用有效窗口内的原始 Full 分数，门槛以原始槽位物品为基准。
        raw_scores = full[row, :row_length].double().numpy()
        values_L = embeddings[items[row, :row_length].to(embeddings.device)]
        values = values_L[:50]
        original_anchor = (values*weights[:, None]).sum(0)
        anchor = original_anchor.clone()
        initial = measure(student, user, torch.cat((anchor[None], anchor[None]-values*weights[:, None]), 0), peers, context)
        removal = initial["J"][0]-initial["J"][1:]
        all_risks.extend(removal.tolist())
        # 只处理保留时会提高原列表风险的物品，保留初始归因非正的槽位。
        targets = sorted(
            (position for position in range(prefix, 50) if removal[position] > 0),
            key=lambda position: (-removal[position], position),
        )
        rng = random.Random(parameters["seed"]+user)
        for target in targets:
            head = target < 10
            if head and heads >= head_budget:
                failures["head_budget_reached"] += 1
                continue
            if not head and tails >= tail_budget:
                continue
            eligible = np.flatnonzero(available & (raw_scores >= eta * raw_scores[target])).tolist()
            if not eligible:
                failures["no_quality_candidate"] += 1
                continue
            candidates = rng.sample(eligible, min(parameters["proposal_count"], len(eligible)))
            masked = anchor-weights[target]*values_L[target]
            candidate_indices = torch.as_tensor(candidates, dtype=torch.long, device=embeddings.device)
            proposed = masked[None]+weights[target]*values_L[candidate_indices]
            states = torch.cat((original_anchor[None], anchor[None], masked[None], proposed), 0)
            measured = measure(student, user, states, peers, context)
            current = float(measured["J"][1])
            feasible = [j for j in range(len(candidates)) if current - measured["J"][j+3] > 1e-9]
            if not feasible:
                failures["no_actual_improvement"] += 1
                continue
            # 随机提议后，确定性地选择本轮 J 最小的严格改善候选，同分优先原始排名。
            selected = min(feasible, key=lambda j: (float(measured["J"][j+3]), candidates[j]))
            candidate = candidates[selected]
            after, mask_J = float(measured["J"][selected+3]), float(measured["J"][2])
            assert current-after > 1e-9
            anchor = states[selected+3]
            output[target] = int(items[row, candidate])
            available[candidate]=False
            heads += int(head)
            tails += int(not head)
            local.append(dict(user_id=user, target_rank=target+1, target_item_id=original[target],
                candidate_rank=candidate+1, candidate_item_id=output[target], head_target=head,
                initial_mask_risk=float(removal[target]), current_deletion_risk=current-mask_J,
                candidate_insertion_risk=after-mask_J, actual_gain=current-after,
                original_J_same_batch=float(measured["J"][0]), current_J=current, masked_J=mask_J, after_J=after,
                target_quality=float(raw_scores[target]), candidate_quality=float(raw_scores[candidate]), eta=eta,
                proposed_candidates=len(candidates), improving_candidates=len(feasible),
                mean_q_friend_before=float(measured["mean_q_friend"][1]), mean_q_friend_after=float(measured["mean_q_friend"][selected+3]),
                mean_q_nonfriend_before=float(measured["mean_q_nonfriend"][1]), mean_q_nonfriend_after=float(measured["mean_q_nonfriend"][selected+3])))
        # 同批复核完整原始/最终表示；数值批差导致越过原始J则整用户回退。
        final = measure(student, user, torch.stack((original_anchor, anchor)), peers, context)["J"]
        rollback = bool(final[1] > final[0]+1e-12)
        if rollback:
            output, local, heads, tails = original.copy(), [], 0, 0
        assert output[:prefix] == original[:prefix] and len(set(output)) == 50
        records.extend(local)
        results.append(output)
        user_stats.append(dict(user_id=user, applicable=True, replacements=len(local), head_replacements=heads,
            tail_replacements=tails, rollback=rollback, original_J=float(final[0]),
            final_J=float(final[0] if rollback else final[1])))
        if (row+1) % 128 == 0 or row+1 == len(users):
            print(logger_prefix, row+1, "/", len(users), "seconds", round(time.perf_counter()-started, 1), flush=True)
    result = torch.tensor(results, dtype=torch.long)
    # 归属检查也只认可有效候选，补齐位置替换成物品ID范围之外的哨兵。
    padding = torch.arange(length)[None] >= valid_lengths[:, None]
    sorted_items = items.masked_fill(padding, len(embeddings)).sort(1).values.contiguous()
    positions = torch.searchsorted(sorted_items, result.contiguous())
    assert (positions < length).all() and torch.equal(sorted_items.gather(1, positions), result)
    assert torch.equal(result[:, :prefix], items[:, :prefix])
    assert all(s["head_replacements"] <= head_budget and s["tail_replacements"] <= tail_budget for s in user_stats)
    assert len(records) == sum(s["replacements"] for s in user_stats)
    applicable = [s for s in user_stats if s["applicable"]]
    risks = np.asarray(all_risks)
    diagnostics = dict(protocol=PROTOCOL, quality_rule=parameters["quality_rule"],
        target_selection=parameters["target_selection"], num_users=len(users),
        no_friend_users=sum(s.get("skip_reason") == "no_friends" for s in user_stats),
        no_candidate_users=int((valid_lengths == 50).sum()),
        candidate_window_min=int(valid_lengths.min()), candidate_window_max=int(valid_lengths.max()),
        num_replacements=len(records), replacement_ratio=len(records)/max(1, len(users)*50),
        users_replaced=sum(s["replacements"] > 0 for s in user_stats),
        head_replacements=sum(s["head_replacements"] for s in user_stats),
        tail_replacements=sum(s["tail_replacements"] for s in user_stats),
        nonpositive_initial_mask_slots=int((risks <= 0).sum()),
        all_actual_gains_strictly_positive=all(r["actual_gain"] > 1e-9 for r in records),
        initial_mask_risk_quantiles=dict(zip(("min", "p01", "p10", "p50", "p90", "p99", "max"),
            np.quantile(risks, [0, .01, .1, .5, .9, .99, 1]).tolist())) if len(risks) else {},
        mean_original_J=float(np.mean([s["original_J"] for s in applicable])) if applicable else None,
        mean_final_J=float(np.mean([s["final_J"] for s in applicable])) if applicable else None,
        rollbacks=[s["user_id"] for s in user_stats if s["rollback"]], failures=failures,
        prefix_unique_candidate_and_budget_pass=True, user_statistics=user_stats,
        execution_seconds=time.perf_counter()-started)
    return result, records, diagnostics



def validate_item_replacement_config(config: dict) -> None:
    """校验统一质量门槛与提议数，拒绝仍使用旧版规则的覆盖配置。"""
    cfg = config["defense"]
    legacy_keys = sorted({"eta_head", "eta_tail", "candidate_fraction"}.intersection(cfg))
    if legacy_keys:
        raise ValueError(f"item_replacement已弃用配置项 {legacy_keys}，请使用统一的 eta 和贪心选择")
    expected = dict(mode="item_replacement", implementation=IMPLEMENTATION,
        enabled=True, target_training=False, global_length=5000, sampled_length=1000,
        protected_prefix=0, head_budget=10, tail_budget=40,
        **TRAINING)
    if int(config["target"]["topk"]) != 50:
        raise ValueError("item_replacement currently requires target.topk=50")
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"item_replacement protocol mismatch: {key} must equal {value!r}")
    count = cfg.get("proposal_count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("item_replacement.proposal_count must be a positive integer")
    eta = cfg.get("eta")
    if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not 0 < eta <= 1 or not math.isfinite(eta):
        raise ValueError("item_replacement.eta must be finite and in (0, 1]")


def source_paths(config: dict, bundle) -> tuple[dict, dict]:
    """统一从实际目标来源取冻结嵌入，不把其他运行或采样排名当成全目录输入。"""
    from utils.artifacts import get_target_stage_dir, get_stage_dir
    target = Path(get_target_stage_dir(config))
    topk = Path(get_stage_dir(config, "target_topk"))
    paths = dict(target=target/"model.ckpt", users=target/"user_embeddings.pt",
        items=target/"item_embeddings.pt", graph=Path(bundle.social_edges_path),
        train=Path(bundle.train_interactions_path), val=Path(bundle.val_interactions_path),
        test=Path(bundle.test_interactions_path), original_top50=topk/"topk_original.csv")
    sources = {name: dict(path=str(path.resolve()), sha256=sha256_file(path))
               for name, path in paths.items()}
    return paths, sources


def _artifact_hashes(directory: Path) -> dict:
    """记录模型、上下文、排名和列表实际字节，完成标记不能替代依赖检查。"""
    return {str(p.relative_to(directory)): sha256_file(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "artifact_manifest.json" and not p.name.endswith(".tmp")}


def seal_item_replacement_artifacts(config: dict, bundle, directory: Path, scope: str) -> dict:
    """阶段最后写清单；源码版本、目标来源、配置、候选空间分别绑定。"""
    _, sources = source_paths(config, bundle)
    manifest = dict(implementation=IMPLEMENTATION, seed=int(config["seed"]), scope=scope,
        source_sha256=sha256_file(Path(__file__)), sources=sources,
        settings=config["defense"], files=_artifact_hashes(directory))
    write_json(directory/"artifact_manifest.json", manifest)
    return manifest


def audit_item_replacement_artifacts(config: dict, bundle, directory: Path, scope: str) -> dict:
    """只接受与当前输入逐项一致的正式缓存；旧探索结果按只读历史保存。"""
    validate_item_replacement_config(config)
    manifest = read_json(directory/"artifact_manifest.json")
    _, sources = source_paths(config, bundle)
    expected = dict(implementation=IMPLEMENTATION, seed=int(config["seed"]), scope=scope,
        source_sha256=sha256_file(Path(__file__)), sources=sources, settings=config["defense"])
    _require(manifest, expected, directory)
    if manifest["files"] != _artifact_hashes(directory):
        raise ValueError(f"item_replacement artifact contents changed: {directory}")
    return manifest


def prepare_item_replacement_defender(config: dict, bundle, directory: Path):
    """公共 Top-K 阶段训练一次教师和学生，随后两个外部攻击共享发布列表。"""
    validate_item_replacement_config(config)
    directory.mkdir(parents=True, exist_ok=True)
    paths, sources = source_paths(config, bundle)
    table = global_ranking(config, bundle, paths, sources, directory)
    student, embeddings, context = train_defender(config, paths, sources, table, directory/"defender")
    return table, student, embeddings, context


def publish_item_replacement(config: dict, bundle, directory: Path) -> dict[int, list[int]]:
    """全目录发布只使用物品列表和私有社交图，不接收推荐测试正例。"""
    table, student, embeddings, context = prepare_item_replacement_defender(config, bundle, directory)
    result = defend_scope(config["seed"], "global", table, student, embeddings, context, directory,
                          defense_config=config["defense"])
    seal_item_replacement_artifacts(config, bundle, directory, "global")
    return dict(zip(table["user_ids"].tolist(), result.tolist()))


def load_student_head(checkpoint: Path, dimension: int, device: torch.device):
    """兼容当前方法已有分类头与整学生检查点，仅恢复单个分类器。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved["model_state"]
    if any(key.startswith("attack_head.") for key in state):
        state = {key.removeprefix("attack_head."): value for key, value in state.items()
                 if key.startswith("attack_head.")}
    model = AttackMLP(dimension*4, TRAINING["hidden_dims"], TRAINING["dropout"]).to(device)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def reapply_item_replacement_on_sampled_ranking(config: dict, bundle, ranking_data,
                                   global_dir: Path, output_dir: Path):
    """采样用户重新聚合和 Mask，同伴始终使用全目录原始 Top50 的冻结表示。"""
    from utils.sampled_ranking import score_sampled_candidates_from_embeddings
    audit_item_replacement_artifacts(config, bundle, global_dir, "global")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, _ = source_paths(config, bundle)
    embeddings = torch.load(paths["items"], map_location="cpu", weights_only=False).detach()
    users = torch.load(paths["users"], map_location="cpu", weights_only=False).detach()
    context = torch.load(global_dir/"defender/fixed_context.pt", map_location="cpu", weights_only=False)
    student_path = global_dir/"defender/student_head.pt"
    student = load_student_head(student_path, embeddings.shape[1], device)
    scores = score_sampled_candidates_from_embeddings(user_embeddings=users,
        item_embeddings=embeddings, ranking_data=ranking_data, device=device, batch_size=1024)
    columns = scores.argsort(dim=1, descending=True, stable=True)
    table = dict(user_ids=ranking_data.users, item_ids=ranking_data.candidates.gather(1, columns),
        full_scores=scores.gather(1, columns).double(), candidate_sha256=ranking_data.candidate_sha256)
    # 复用替换核心，采样绑定额外记录其全目录模型和上下文，绝不重新训练。
    output_dir.mkdir(parents=True, exist_ok=True)
    binding = dict(parameters=parameters(config["seed"], 1000, config["defense"]), candidate_sha256=ranking_data.candidate_sha256,
        ranking_sha256=_tensor_hash(table["user_ids"],table["item_ids"],table["full_scores"]),
        student_sha256=sha256_file(student_path),
        context_sha256=sha256_file(global_dir/"defender/fixed_context.pt"))
    frozen_json(output_dir/"source_binding.json", binding)
    result, records, statistics = defend(student=student, items=table["item_ids"], users=table["user_ids"],
        full=table["full_scores"], embeddings=embeddings.to(device),
        peers=context["global_representations"].to(device), context=context,
        weights=context["rank_weights"].to(device), parameters=binding["parameters"], logger_prefix="item_replacement/sampled")
    save_tensor(output_dir/"lists.pt", dict(user_ids=table["user_ids"],items=result))
    save_tensor(output_dir/"original_lists.pt", dict(user_ids=table["user_ids"],items=table["item_ids"][:,:50]))
    write_json(output_dir/"records.json", records)
    write_json(output_dir/"report.json", dict(binding=binding,statistics=statistics))
    seal_item_replacement_artifacts(config, bundle, output_dir, "sampled_test")
    return (dict(zip(table["user_ids"].tolist(), result.tolist())),
            dict(zip(table["user_ids"].tolist(), table["item_ids"][:,:50].tolist())), statistics)
