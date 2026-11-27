from __future__ import annotations

import torch
from torch.utils.data import Dataset


def build_user_features(
    behavior_user: torch.Tensor,
    social_user: torch.Tensor,
    item_embeddings: torch.Tensor,
    topk: dict[int, list[int]],
) -> torch.Tensor:


    if behavior_user.shape != social_user.shape:
        raise ValueError("Behavior and social user tensors must have identical shapes")
    num_users, _ = behavior_user.shape
    if set(topk) != set(range(num_users)):
        raise ValueError("Top-K results must contain every zero-based user id exactly once")
    rows: list[torch.Tensor] = []
    for user_id in range(num_users):
        item_ids = topk[user_id]
        if not item_ids:
            raise ValueError(f"User {user_id} has an empty Top-K list")
        indices = torch.tensor(item_ids, dtype=torch.long)
        if int(indices.min()) < 0 or int(indices.max()) >= item_embeddings.shape[0]:
            raise ValueError(f"User {user_id} Top-K contains an out-of-range item id")
        recommended = item_embeddings[indices]
        variance = (
            recommended.var(dim=0, unbiased=True)
            if len(item_ids) > 1
            else torch.zeros_like(recommended[0])
        )
        rows.append(
            torch.cat(
                (
                    behavior_user[user_id],
                    social_user[user_id],
                    recommended.mean(dim=0),
                    variance,
                ),
                dim=0,
            )
        )
    return torch.stack(rows, dim=0).float().contiguous()


def build_pair_features(user_features: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """把 ``[B,2]`` 用户对转换为 ``[x_u,x_v,|x_u-x_v|,x_u*x_v]``。"""

    left = user_features[pairs[:, 0]]
    right = user_features[pairs[:, 1]]
    return torch.cat((left, right, (left - right).abs(), left * right), dim=-1)


class PairFeatureDataset(Dataset):


    def __init__(
        self,
        user_features: torch.Tensor,
        pairs: list[tuple[int, int]],
        labels: list[int],
    ) -> None:


        if len(pairs) != len(labels):
            raise ValueError("pairs and labels must have identical lengths")
        self.user_features = user_features
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:


        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:

        left, right = self.pairs[index]
        left_feature = self.user_features[left]
        right_feature = self.user_features[right]
        feature = torch.cat(
            (
                left_feature,
                right_feature,
                torch.abs(left_feature - right_feature),
                left_feature * right_feature,
            ),
            dim=0,
        )
        return feature, torch.tensor(float(self.labels[index]), dtype=torch.float32)
