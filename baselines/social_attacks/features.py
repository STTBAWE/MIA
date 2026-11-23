"""作者公开特征的批量实现；只使用冻结的社交分支原始参数。"""

from __future__ import annotations

import torch
from torch import nn

from baselines.social_attacks import METHODS

EPSILON = 1e-8


def canonical_pairs(pairs: torch.Tensor, num_users: int) -> torch.Tensor:
    """无向关系统一较小 ID 在左；禁止浮点 ID、自环或越界用户。"""

    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype not in (torch.int32, torch.int64):
        raise ValueError("Pairs must be an integer tensor with shape [B,2]")
    pairs = pairs.long().sort(dim=1).values
    if bool(((pairs < 0) | (pairs >= num_users)).any()) or bool((pairs[:, 0] == pairs[:, 1]).any()):
        raise ValueError("Pairs contain out-of-range users or self-relations")
    return pairs


def build_inputs(method: str, social_user: torch.Tensor, social_item: torch.Tensor,
                 topk: dict[int, list[int]], k: int) -> dict[str, torch.Tensor]:
    """构造小规模用户级缓存，不展开用户对；不读取行为或目标 embedding。"""

    if method not in METHODS:
        raise ValueError(f"Unknown social attack: {method}")
    social_user = social_user.detach().cpu().float().contiguous()
    social_item = social_item.detach().cpu().float().contiguous()
    if (social_user.ndim != 2 or social_item.ndim != 2 or social_user.shape[1] != social_item.shape[1]
            or min(*social_user.shape, *social_item.shape, k) < 1):
        raise ValueError("Social embedding shapes are incompatible")
    if not bool(torch.isfinite(social_user).all() and torch.isfinite(social_item).all()):
        raise ValueError("Social embeddings must be finite")
    if set(topk) != set(range(len(social_user))) or any(len(row) != k for row in topk.values()):
        raise ValueError("Published Top-K must cover every user with exactly K items")
    items = torch.tensor([topk[u] for u in range(len(social_user))], dtype=torch.long)
    if bool(((items < 0) | (items >= len(social_item))).any()):
        raise ValueError("Published Top-K contains an out-of-range item")
    if k > 1 and bool((items.sort(1).values.diff(dim=1) == 0).any()):
        raise ValueError("Published Top-K contains duplicate items")
    if method == "en_miars":
        # 与作者一致等权平均，不能误用 Ours 的排名权重或 SMIA 的双分支物品均值。
        means = torch.cat([social_item[chunk].mean(1) for chunk in items.split(256)])
        return {"mean_embeddings": means}
    return {"topk_items": items, "social_user_embeddings": social_user,
            "social_item_embeddings": social_item}


class SocialPairFeatures(nn.Module):
    """在设备上按批次构造 2d / 8K 特征，所有缓存均为无梯度 buffer。"""

    def __init__(self, method: str, inputs: dict[str, torch.Tensor]) -> None:
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown social attack: {method}")
        self.method = method
        expected = ({"mean_embeddings"} if method == "en_miars" else
                    {"topk_items", "social_user_embeddings", "social_item_embeddings"})
        if set(inputs) != expected:
            raise ValueError("Feature input fields do not match the selected method")
        for key, value in inputs.items():
            if not isinstance(value, torch.Tensor) or value.ndim != 2 or min(value.shape) < 1:
                raise ValueError(f"Invalid feature input tensor: {key}")
            if key == "topk_items":
                if value.dtype != torch.long:
                    raise ValueError("Top-K IDs must be int64")
            elif value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
                raise ValueError("Embedding caches must be finite float32 tensors")
            self.register_buffer(key, value.detach().clone(), persistent=False)
        if method == "en_miars":
            self.num_users = len(self.mean_embeddings)
            self.input_dim = 2 * self.mean_embeddings.shape[1]
        else:
            if (len(self.topk_items) != len(self.social_user_embeddings)
                    or self.social_user_embeddings.shape[1] != self.social_item_embeddings.shape[1]):
                raise ValueError("Social user/item representations and Top-K do not align")
            if bool(((self.topk_items < 0) | (self.topk_items >= len(self.social_item_embeddings))).any()):
                raise ValueError("Cached Top-K contains an out-of-range item")
            if self.topk_items.shape[1] > 1 and bool((self.topk_items.sort(1).values.diff(dim=1) == 0).any()):
                raise ValueError("Cached Top-K contains duplicate items")
            self.num_users = len(self.topk_items)
            self.input_dim = 8 * self.topk_items.shape[1]

    def _direction(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """每类距离完整保留 K 个位置，再按 L1、L2、余弦、BC 的次序拼接。"""

        items = self.social_item_embeddings[self.topk_items[source]]
        other = self.social_user_embeddings[target, None, :]
        delta = items - other
        l1 = delta.abs().sum(-1)
        l2 = delta.square().sum(-1).sqrt()
        denominator = (items.norm(dim=-1) * other.norm(dim=-1)).clamp_min(EPSILON)
        cosine = 1 - (items * other).sum(-1) / denominator
        # 保留作者的 ||e+h||_1 分母，不替换成另一种 Bray-Curtis 定义。
        bray_curtis = l1 / (items + other).abs().sum(-1).clamp_min(EPSILON)
        return torch.cat((l1, l2, cosine, bray_curtis), dim=-1)

    @torch.no_grad()
    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        """只计算冻结特征；分类器在此函数之外正常反向传播。"""

        pairs = canonical_pairs(pairs, self.num_users)
        left, right = pairs[:, 0], pairs[:, 1]
        if self.method == "en_miars":
            result = torch.cat((self.mean_embeddings[left], self.mean_embeddings[right]), -1)
        else:
            result = torch.cat((self._direction(left, right), self._direction(right, left)), -1)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Social baseline features contain non-finite values")
        return result
