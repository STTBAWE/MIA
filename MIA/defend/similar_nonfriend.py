"""根据训练历史寻找相似非朋友，预热后对随机配对的最终用户表示施加 MSE。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

from data.io import read_interactions_csv, read_json, read_social_edges_csv, write_json
from defend.common import file_sha256

IMPLEMENTATION = "similar_nonfriend_alignment_v1"


def validate_config(config: dict) -> None:
    """限定单域适配的训练协议，防止从其他方法误用成熟目标权重。"""

    cfg = config["defense"]
    if (cfg.get("mode") != "similar_nonfriend" or cfg.get("enabled") is not True
            or cfg.get("implementation") != IMPLEMENTATION or cfg.get("target_training") is not True):
        raise ValueError("similar_nonfriend requires its own enabled target-training configuration")
    for key, default, minimum in (("num_neighbors", 10, 1), ("block_size", 512, 1), ("warmup_epochs", 5, 0)):
        value = cfg.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"similar_nonfriend.{key} must be an integer >= {minimum}")
    weight = cfg.get("lambda_sim", 0.1)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError("similar_nonfriend.lambda_sim must be finite and nonnegative")


def build_similar_nonfriends(num_users: int, num_items: int, interactions: list,
                            edges: list, count: int = 10, block_size: int = 512) -> dict:
    """分块求每个用户的正 Jaccard 非朋友前若干名；集合有方向，不改变原 UU 图。"""

    if min(num_users, num_items, count, block_size) < 1:
        raise ValueError("User/item counts, neighbor count and block size must be positive")
    friends = [set() for _ in range(num_users)]
    for u, v in edges:
        if not (0 <= u < num_users and 0 <= v < num_users):
            raise ValueError("Private graph contains an out-of-range user")
        if u != v:
            friends[u].add(v)
            friends[v].add(u)
    rows = np.asarray([x[0] for x in interactions], dtype=np.int64)
    cols = np.asarray([x[1] for x in interactions], dtype=np.int64)
    if ((rows < 0) | (rows >= num_users)).any() or ((cols < 0) | (cols >= num_items)).any():
        raise ValueError("Training history contains an out-of-range user/item")
    matrix = csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(num_users, num_items))
    matrix.sum_duplicates()
    matrix.data.fill(1)  # 历史是集合，重复交互和交互权重不影响 Jaccard。
    degree = matrix.getnnz(axis=1)
    transpose = matrix.T.tocsr()
    ids = np.zeros((num_users, count), dtype=np.int64)
    similarities = np.zeros((num_users, count), dtype=np.float64)
    mask = np.zeros((num_users, count), dtype=bool)
    for start in range(0, num_users, block_size):
        overlap = (matrix[start:start + block_size] @ transpose).tocsr()
        for local in range(overlap.shape[0]):
            u = start + local
            left, right = overlap.indptr[local:local + 2]
            candidates, common = overlap.indices[left:right], overlap.data[left:right]
            valid = np.asarray([v != u and v not in friends[u] for v in candidates], dtype=bool)
            candidates, common = candidates[valid], common[valid]
            scores = common.astype(np.float64) / (degree[u] + degree[candidates] - common)
            # 稀疏乘积只包含共同交互大于零的用户对，不用零相似度补足。
            order = np.lexsort((candidates, -scores))[:count]
            size = len(order)
            ids[u, :size], similarities[u, :size], mask[u, :size] = candidates[order], scores[order], True
    return {"neighbor_ids": torch.from_numpy(ids), "similarities": torch.from_numpy(similarities),
            "mask": torch.from_numpy(mask)}


def load_neighbors(config: dict, bundle, directory: Path, *, prepare: bool = False) -> tuple[dict, dict]:
    """仅 Stage 1 创建集合；其他阶段校验来源、内容及数学语义，不能静默重建。"""

    validate_config(config)
    cfg = config["defense"]
    if not bundle.train_interactions_path:
        raise ValueError("similar_nonfriend requires an explicit training-interactions split")
    edges = read_social_edges_csv(bundle.social_edges_path)
    binding = dict(implementation=IMPLEMENTATION, num_users=bundle.num_users, num_items=bundle.num_items,
                   num_neighbors=cfg.get("num_neighbors", 10),
                   train_interactions_sha256=file_sha256(bundle.train_interactions_path),
                   private_graph_sha256=file_sha256(bundle.social_edges_path),
                   selection="positive_jaccard_top_m_nonfriends_then_ascending_user_ids")
    path, manifest = directory / "similar_nonfriends.pt", directory / "manifest.json"
    if not path.exists() and not manifest.exists() and prepare:
        neighbors = build_similar_nonfriends(bundle.num_users, bundle.num_items,
            read_interactions_csv(bundle.train_interactions_path), edges,
            binding["num_neighbors"], cfg.get("block_size", 512))
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(neighbors, path)
        counts = neighbors["mask"].sum(1)
        write_json(manifest, dict(binding=binding, neighbors_sha256=file_sha256(path), statistics=dict(
            applicable_users=int((counts > 0).sum()), no_similar_nonfriend_users=int((counts == 0).sum()),
            fewer_than_requested_users=int(((counts > 0) & (counts < binding["num_neighbors"])).sum()),
            num_directed_neighbors=int(counts.sum()))))
    if not path.is_file() or not manifest.is_file():
        raise FileNotFoundError("Similar nonfriend cache is missing/incomplete; run the target stage")
    saved = read_json(manifest)
    if saved.get("binding") != binding or saved.get("neighbors_sha256") != file_sha256(path):
        raise ValueError("Similar nonfriend cache/source mismatch; use a new run_tag")
    neighbors = torch.load(path, map_location="cpu", weights_only=True)
    ids, scores, mask = neighbors["neighbor_ids"], neighbors["similarities"], neighbors["mask"]
    expected_shape = (bundle.num_users, binding["num_neighbors"])
    if (ids.shape != expected_shape or scores.shape != expected_shape or mask.shape != expected_shape
            or ids.dtype != torch.long or scores.dtype != torch.float64 or mask.dtype != torch.bool):
        raise ValueError("Similar nonfriend cache has an incompatible shape/dtype")
    if (((ids < 0) | (ids >= bundle.num_users)).any() or not torch.isfinite(scores).all()
            or ((scores[mask] <= 0) | (scores[mask] > 1)).any()):
        raise ValueError("Similar nonfriend cache has invalid IDs/similarities")
    friends = [set() for _ in range(bundle.num_users)]
    for u, v in edges:
        friends[u].add(v)
        friends[v].add(u)
    for u in range(bundle.num_users):
        size = int(mask[u].sum())
        values, similarity = ids[u, :size].tolist(), scores[u, :size].tolist()
        if (not mask[u, :size].all() or mask[u, size:].any() or len(set(values)) != size
                or any(v == u or v in friends[u] for v in values)
                or sorted(zip(values, similarity), key=lambda x: (-x[1], x[0])) != list(zip(values, similarity))):
            raise ValueError("Similar nonfriend cache violates selection/order semantics")
    contract = dict(mode="similar_nonfriend", **binding, seed=int(config["seed"]),
                    lambda_sim=float(cfg.get("lambda_sim", 0.1)), warmup_epochs=cfg.get("warmup_epochs", 5),
                    loss="mse_mean_over_unique_batch_users_and_dimensions", representation="final_fused",
                    gradients="both_sides", sampling="numpy_seedsequence_seed_epoch1_batch0_v1",
                    neighbors_sha256=saved["neighbors_sha256"], manifest_sha256=file_sha256(manifest))
    return neighbors, contract


class SimilarNonfriendRegularizer(nn.Module):
    """只保存固定集合；每个批次独立配对，双方使用当前表示并正常反向传播。"""

    def __init__(self, neighbors: dict, seed: int, warmup_epochs: int = 5) -> None:
        super().__init__()
        # 采样固定在 CPU，避免 GPU 随机流影响模型 Dropout；这些集合没有可训练参数。
        self.neighbor_ids = neighbors["neighbor_ids"].cpu().numpy().copy()
        self.counts = neighbors["mask"].sum(1).cpu().numpy().copy()
        self.seed, self.warmup_epochs = seed, warmup_epochs

    def sample_pairs(self, batch_users: list[int], epoch: int, batch_index: int) -> np.ndarray:
        """轮次从1、批次从0开始；同批用户去重并升序，重启同一批次得到相同配对。"""

        users = np.unique(np.asarray(batch_users, dtype=np.int64))
        if ((users < 0) | (users >= len(self.counts))).any():
            raise ValueError("Batch contains an out-of-range user")
        users = users[self.counts[users] > 0]
        if not len(users):
            return np.empty((0, 2), dtype=np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, batch_index]))
        positions = rng.integers(0, self.counts[users])
        return np.column_stack((users, self.neighbor_ids[users, positions]))

    def forward(self, user_repr: torch.Tensor, batch_users: list[int], *, epoch: int,
                batch_index: int, weight: float) -> tuple[torch.Tensor | None, int]:
        """预热/零权重/空批次不增加损失路径；有效配对按用户和维度平均 MSE。"""

        if epoch <= self.warmup_epochs or weight == 0:
            return None, 0
        pairs = self.sample_pairs(batch_users, epoch, batch_index)
        if not len(pairs):
            return None, 0
        pairs = torch.as_tensor(pairs, dtype=torch.long, device=user_repr.device)
        loss = (user_repr[pairs[:, 0]] - user_repr[pairs[:, 1]]).square().mean()
        return loss, len(pairs)
