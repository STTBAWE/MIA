"""固定真实非朋友采样，对当前最终用户表示施加双侧梯度的均值 MSE。"""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch import nn

from data.io import read_json, read_social_edges_csv, write_json
from defend.common import file_sha256

IMPLEMENTATION = "nonfriend_mean_mse_v1"


def validate_config(config: dict) -> None:
    """检查可调整的采样数和权重，距离与梯度定义在首版中固定。"""

    cfg = config["defense"]
    if cfg.get("mode") != "nonfriend_mean" or cfg.get("enabled") is not True:
        raise ValueError("nonfriend_mean must be explicitly enabled")
    if cfg.get("implementation") != IMPLEMENTATION or cfg.get("target_training") is not True:
        raise ValueError("nonfriend_mean requires nonfriend_mean_mse_v1 and target_training=true")
    count = cfg.get("num_nonfriends", 10)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("nonfriend_mean.num_nonfriends must be a positive integer")
    weight = cfg.get("lambda_nonfriend", 0.1)
    if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or weight < 0:
        raise ValueError("nonfriend_mean.lambda_nonfriend must be finite and nonnegative")


def sample_nonfriends(num_users: int, edges: list, count: int, seed: int) -> dict:
    """独立随机流均匀无放回采样；不足时取全部，无非朋友时保留空掩码。"""

    if num_users < 1 or count < 1:
        raise ValueError("num_users and count must be positive")
    friends = [set() for _ in range(num_users)]
    for u, v in edges:
        if not (0 <= u < num_users and 0 <= v < num_users):
            raise ValueError("Private graph contains an out-of-range user")
        if u != v:
            friends[u].add(v)
            friends[v].add(u)
    ids = torch.zeros((num_users, count), dtype=torch.long)
    mask = torch.zeros((num_users, count), dtype=torch.bool)
    rng = random.Random(seed)  # 不消耗推荐训练或模型初始化的随机流。
    for u in range(num_users):
        available = num_users - 1 - len(friends[u])
        size = min(count, available)
        if not size:
            continue
        if available == size or available < num_users // 2:
            pool = [v for v in range(num_users) if v != u and v not in friends[u]]
            selected = pool if available == size else rng.sample(pool, size)
        else:
            # 稀疏社交图用拒绝采样，避免为每个用户建立 O(U) 的非朋友列表。
            chosen = set()
            while len(chosen) < size:
                v = rng.randrange(num_users)
                if v != u and v not in friends[u]:
                    chosen.add(v)
            selected = sorted(chosen)
        ids[u, :size] = torch.tensor(sorted(selected), dtype=torch.long)
        mask[u, :size] = True
    return {"neighbor_ids": ids, "mask": mask}


def load_samples(config: dict, bundle, directory: Path, *, prepare: bool = False) -> tuple[dict, dict]:
    """校验采样、来源和参数，权重变化可复用采样但不得复用旧模型。"""

    validate_config(config)
    cfg = config["defense"]
    edges = read_social_edges_csv(bundle.social_edges_path)
    binding = dict(implementation=IMPLEMENTATION, num_users=bundle.num_users, seed=int(config["seed"]),
                   num_nonfriends=cfg.get("num_nonfriends", 10), private_graph_sha256=file_sha256(bundle.social_edges_path))
    path, manifest = directory / "nonfriends.pt", directory / "manifest.json"
    if not path.exists() and not manifest.exists() and prepare:
        samples = sample_nonfriends(bundle.num_users, edges, binding["num_nonfriends"], binding["seed"])
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(samples, path)
        counts = samples["mask"].sum(1)
        write_json(manifest, dict(binding=binding, samples_sha256=file_sha256(path),
                                 no_nonfriend_users=int((counts == 0).sum()),
                                 fewer_than_requested_users=int((counts < binding["num_nonfriends"]).sum())))
    if not path.is_file() or not manifest.is_file():
        raise FileNotFoundError("Nonfriend samples are missing/incomplete; run the target stage")
    saved = read_json(manifest)
    if saved.get("binding") != binding or saved.get("samples_sha256") != file_sha256(path):
        raise ValueError("Nonfriend sampling cache/source mismatch; use a new run_tag")
    samples = torch.load(path, map_location="cpu", weights_only=True)
    ids, mask = samples["neighbor_ids"], samples["mask"]
    if ids.shape != (bundle.num_users, binding["num_nonfriends"]) or mask.shape != ids.shape:
        raise ValueError("Nonfriend sampling cache has an incompatible shape")
    if ids.dtype != torch.long or mask.dtype != torch.bool or ((ids < 0) | (ids >= bundle.num_users)).any():
        raise ValueError("Nonfriend sampling cache has invalid dtype or user IDs")
    # 文件哈希之外也审计数学语义：排除完整真实图、自己和同一用户内的重复项。
    friends = [set() for _ in range(bundle.num_users)]
    for u, v in edges:
        friends[u].add(v)
        friends[v].add(u)
    for u in range(bundle.num_users):
        values = ids[u][mask[u]].tolist()
        if len(values) != min(binding["num_nonfriends"], bundle.num_users - 1 - len(friends[u])):
            raise ValueError("Nonfriend sample count is inconsistent with the private graph")
        if len(set(values)) != len(values) or any(v == u or v in friends[u] for v in values):
            raise ValueError("Nonfriend samples include self, friends or duplicates")
    contract = dict(mode="nonfriend_mean", **binding, lambda_nonfriend=float(cfg.get("lambda_nonfriend", 0.1)),
                    loss="mse_mean_over_applicable_users_and_dimensions", representation="final_fused",
                    gradients="both_sides", samples_sha256=saved["samples_sha256"], manifest_sha256=file_sha256(manifest))
    # 训练交互不影响非朋友采样，但会影响目标权重；变化时只能复用采样，不能复用模型。
    contract["train_interactions_sha256"] = file_sha256(bundle.train_interactions_path or bundle.interactions_path)
    return samples, contract


class NonfriendMeanRegularizer(nn.Module):
    """无可训练参数：每步从当前表示计算中心，对中心两侧同时求导。"""

    def __init__(self, samples: dict) -> None:
        super().__init__()
        self.register_buffer("neighbor_ids", samples["neighbor_ids"].clone())
        self.register_buffer("mask", samples["mask"].clone())
        self.register_buffer("counts", self.mask.sum(1))
        self.register_buffer("applicable", self.counts > 0)
        self.has_applicable = bool(self.applicable.any())

    def forward(self, user_repr: torch.Tensor) -> torch.Tensor:
        """平均于所有适用用户及维度，不按交互频次加权，不 detach 或额外单位化。"""

        if not self.has_applicable:
            return user_repr.sum() * 0.0
        peers = user_repr[self.neighbor_ids]
        centers = (peers * self.mask.unsqueeze(-1)).sum(1) / self.counts.clamp_min(1).unsqueeze(-1)
        return (user_repr[self.applicable] - centers[self.applicable]).square().mean()
