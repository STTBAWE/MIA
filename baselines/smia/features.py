"""SMIA用户特征和用户对特征。

每名用户由行为表示、社交表示、Top-K物品均值和方差组成；用户对再拼接两端表示、
绝对差和逐元素乘积。这一文件只实现论文特征，不参与数据划分或模型选择。
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


def build_user_features(
    behavior_user: torch.Tensor,
    social_user: torch.Tensor,
    item_embeddings: torch.Tensor,
    topk: dict[int, list[int]],
) -> torch.Tensor:
    """构造所有用户的SMIA四块特征。

    核心逻辑：按照用户ID依次读取行为表示、社交表示及其Top-K物品表示，计算
    Top-K物品的均值和样本方差，最终拼接为 ``[behavior; social; mean; var]``。

    Args:
        behavior_user: 行为分支用户表示，形状为 ``[U,D]``。
        social_user: 社交分支用户表示，形状为 ``[U,D]``。
        item_embeddings: 影子推荐器物品表示，形状为 ``[I,D]``。
        topk: 零起始用户ID到有序Top-K物品ID列表的映射。

    Returns:
        所有用户的SMIA特征，形状为 ``[U,4D]``。

    Raises:
        ValueError: 分支形状不一致、用户缺失、Top-K为空或物品ID越界。
    """

    # 1. 校验两条用户分支及 Top-K 的零起始用户覆盖范围。
    if behavior_user.shape != social_user.shape:
        raise ValueError("Behavior and social user tensors must have identical shapes")
    num_users, _ = behavior_user.shape
    if set(topk) != set(range(num_users)):
        raise ValueError("Top-K results must contain every zero-based user id exactly once")
    # 2. 逐用户读取有序 Top-K 物品表示；排序本身不在此处重新计算。
    rows: list[torch.Tensor] = []
    for user_id in range(num_users):
        item_ids = topk[user_id]
        if not item_ids:
            raise ValueError(f"User {user_id} has an empty Top-K list")
        indices = torch.tensor(item_ids, dtype=torch.long)
        if int(indices.min()) < 0 or int(indices.max()) >= item_embeddings.shape[0]:
            raise ValueError(f"User {user_id} Top-K contains an out-of-range item id")
        recommended = item_embeddings[indices]
        # 原SMIA调用torch.var默认的样本方差（unbiased=True）；K=1时单独置零以避免NaN。
        # 3. 计算 Top-K 物品均值与原 SMIA 定义的无偏样本方差。
        variance = (
            recommended.var(dim=0, unbiased=True)
            if len(item_ids) > 1
            else torch.zeros_like(recommended[0])
        )
        # 4. 拼接四块 ``D`` 维信息，保持行为/社交来源可区分。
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
    # 5. 堆叠为冻结的 ``[U,4D]`` 连续张量，供用户对数据集按需索引。
    return torch.stack(rows, dim=0).float().contiguous()


def build_pair_features(user_features: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """把 ``[B,2]`` 用户对转换为 ``[x_u,x_v,|x_u-x_v|,x_u*x_v]``。"""

    left = user_features[pairs[:, 0]]
    right = user_features[pairs[:, 1]]
    return torch.cat((left, right, (left - right).abs(), left * right), dim=-1)


class PairFeatureDataset(Dataset):
    """按需构造用户对特征，避免x100测试一次性占用大量内存。"""

    def __init__(
        self,
        user_features: torch.Tensor,
        pairs: list[tuple[int, int]],
        labels: list[int],
    ) -> None:
        """保存冻结用户特征、待判断用户对及其二分类标签。

        Args:
            user_features: 用户级SMIA表示，形状为 ``[U,F]``。
            pairs: 用户对列表，每个元素为两个零起始用户ID。
            labels: 与用户对一一对应的0/1社交关系标签。

        Raises:
            ValueError: 用户对数量与标签数量不一致。
        """

        if len(pairs) != len(labels):
            raise ValueError("pairs and labels must have identical lengths")
        self.user_features = user_features
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:
        """返回当前数据集中用户对的数量。"""

        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """按需生成一个用户对的四块对称特征和浮点标签。

        Args:
            index: 用户对在数据集中的位置。

        Returns:
            ``([x_u;x_v;|x_u-x_v|;x_u*x_v], label)``。
        """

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
