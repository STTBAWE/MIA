"""与SMIA-main对齐的三分支DESIGN目标/影子推荐器。

主分支同时传播社交图和用户—物品图并固定按0.5融合；社交辅助分支和交互辅助
分支各自拥有独立embedding。训练损失由三项BPR、三套初始embedding正则和可选
六个有向蒸馏项组成。VB不在模型内部增加门控，仍使用主分支固定融合。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


DESIGN_IMPLEMENTATION = "smia_main_design_v1"


class SocialGCN(nn.Module):
    """无参数社交传播：每层聚合一阶邻居并平均初始层和所有传播层。"""

    def __init__(self, num_layers: int) -> None:
        """记录社交传播层数；该编码器没有可训练参数。"""

        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        self.num_layers = int(num_layers)

    def forward(self, user_embeddings: torch.Tensor, social_matrix: torch.Tensor) -> torch.Tensor:
        """在行归一化社交矩阵上传播 ``[U,D]`` 用户embedding。"""

        states = [user_embeddings]
        state = user_embeddings
        for _ in range(self.num_layers):
            state = torch.sparse.mm(social_matrix, state)
            states.append(state)
        return torch.stack(states, dim=0).mean(dim=0)


class InteractionGCN(nn.Module):
    """无参数二部图传播：用户从物品聚合，物品从用户聚合。"""

    def __init__(self, num_layers: int) -> None:
        """记录用户—物品二部图传播层数；该编码器没有可训练参数。"""

        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        self.num_layers = int(num_layers)

    def forward(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回层平均后的用户行为表示和物品表示。"""

        user_states = [user_embeddings]
        item_states = [item_embeddings]
        user_state = user_embeddings
        item_state = item_embeddings
        for _ in range(self.num_layers):
            next_user_state = torch.sparse.mm(user_to_item, item_state)
            next_item_state = torch.sparse.mm(item_to_user, user_state)
            user_state, item_state = next_user_state, next_item_state
            user_states.append(user_state)
            item_states.append(item_state)
        return (
            torch.stack(user_states, dim=0).mean(dim=0),
            torch.stack(item_states, dim=0).mean(dim=0),
        )


class DESIGNRecommender(nn.Module):
    """三分支DESIGN推荐器，结构和核心损失与本地SMIA-main保持一致。"""

    implementation = DESIGN_IMPLEMENTATION

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        num_layers: int,
        reg_weight: float,
        distill_weight: float = 0.0,
    ) -> None:
        """创建主分支、社交辅助分支和交互辅助分支的六张独立embedding表。"""

        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.reg_weight = float(reg_weight)
        self.distill_weight = float(distill_weight)

        # Twin/main branch.
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        # Social-only auxiliary branch.
        self.social_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.social_item_embedding = nn.Embedding(num_items, embedding_dim)
        # Rating/UI-only auxiliary branch.
        self.rating_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.rating_item_embedding = nn.Embedding(num_items, embedding_dim)

        self.social_encoder = SocialGCN(num_layers=num_layers)
        self.interaction_encoder = InteractionGCN(num_layers=num_layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """使用Xavier方法初始化三套用户/物品embedding。"""

        for embedding in (
            self.user_embedding,
            self.item_embedding,
            self.social_user_embedding,
            self.social_item_embedding,
            self.rating_user_embedding,
            self.rating_item_embedding,
        ):
            nn.init.xavier_uniform_(embedding.weight)

    @torch.no_grad()
    def export_smia_raw_auxiliary_embeddings(self) -> dict[str, torch.Tensor]:
        """导出旧SMIA特征公式真正使用的四张未传播辅助Embedding表。

        这些张量是模型参数本身，而不是GCN传播后的分支表示。SMIA将rating用户表
        作为行为表示、social用户表作为社交表示，并平均两张辅助物品表。显式接口
        避免统一平台再次把最终推荐表示误当成SMIA原始特征。

        Returns:
            四张位于CPU的独立张量副本，键名明确标注参数语义。
        """

        return {
            "behavior_user_embedding": self.rating_user_embedding.weight.detach().cpu().clone(),
            "social_user_embedding": self.social_user_embedding.weight.detach().cpu().clone(),
            "behavior_item_embedding": self.rating_item_embedding.weight.detach().cpu().clone(),
            "social_item_embedding": self.social_item_embedding.weight.detach().cpu().clone(),
        }

    def compute_all_embeddings(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回推理所需的主用户表示和主物品表示。"""

        state = self.compute_all_embeddings_with_state(user_to_item, item_to_user, social_matrix)
        return state["user_repr"], state["item_repr"]

    def compute_all_embeddings_with_state(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """计算完整三分支状态，供推荐损失和防御方法共同使用。

        主用户表示严格为 ``0.5×社交表示 + 0.5×行为表示``；辅助分支只用于
        DESIGN训练目标，不替换最终推荐表示。

        Args:
            user_to_item: 行归一化 ``[U,I]`` 稀疏交互矩阵。
            item_to_user: 行归一化 ``[I,U]`` 稀疏交互矩阵。
            social_matrix: 行归一化 ``[U,U]`` 社交矩阵；目标阶段为完整私有图，影子阶段为observed图。

        Returns:
            主用户/物品表示及主、辅助社交/行为分支状态，所有最后一维均为 ``D``。
        """

        # 1. 主embedding分别经过社交GCN和交互GCN，再做固定等权融合。
        main_social_user = self.social_encoder(self.user_embedding.weight, social_matrix)
        main_behavior_user, main_item = self.interaction_encoder(
            self.user_embedding.weight,
            self.item_embedding.weight,
            user_to_item,
            item_to_user,
        )
        main_user = 0.5 * main_social_user + 0.5 * main_behavior_user

        # 2. 两个辅助分支使用独立参数，只学习各自单一信息源。
        auxiliary_social_user = self.social_encoder(
            self.social_user_embedding.weight,
            social_matrix,
        )
        auxiliary_social_item = self.social_item_embedding.weight
        auxiliary_rating_user, auxiliary_rating_item = self.interaction_encoder(
            self.rating_user_embedding.weight,
            self.rating_item_embedding.weight,
            user_to_item,
            item_to_user,
        )
        return {
            "user_repr": main_user,
            "item_repr": main_item,
            "social_user_repr": main_social_user,
            "behavior_user_repr": main_behavior_user,
            "aux_social_user_repr": auxiliary_social_user,
            "aux_social_item_repr": auxiliary_social_item,
            "aux_rating_user_repr": auxiliary_rating_user,
            "aux_rating_item_repr": auxiliary_rating_item,
        }

    @staticmethod
    def pair_scores(
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """用用户和物品向量点积计算批量推荐分数。"""

        return (user_repr[user_ids] * item_repr[item_ids]).sum(dim=-1)

    def bpr_loss(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        """计算加权BPR，使正物品分数高于采样负物品。"""

        pos_scores = self.pair_scores(user_repr, item_repr, user_ids, pos_item_ids)
        neg_scores = self.pair_scores(user_repr, item_repr, user_ids, neg_item_ids)
        per_sample = -F.logsigmoid(pos_scores - neg_scores)
        return (per_sample * sample_weights).mean()

    @staticmethod
    def _sampled_ego_regularization(
        user_embedding: nn.Embedding,
        item_embedding: nn.Embedding,
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """只正则当前batch涉及的初始embedding，避免全表正则的额外开销。"""

        return 0.5 * (
            user_embedding(user_ids).pow(2).mean()
            + item_embedding(pos_item_ids).pow(2).mean()
            + item_embedding(neg_item_ids).pow(2).mean()
        )

    @staticmethod
    def _candidate_scores_for_distillation(
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """为正/负两个候选生成分支蒸馏logits。"""

        candidates = torch.stack([item_repr[pos_item_ids], item_repr[neg_item_ids]], dim=1)
        return (user_repr[user_ids].unsqueeze(1) * candidates).mean(dim=-1)

    @staticmethod
    def _directional_distillation(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """计算一个方向的分支知识蒸馏；三个分支共产生六个有向项。"""
        # SMIA-main在student logits与teacher概率之间使用Bernoulli交叉熵。
        return F.binary_cross_entropy_with_logits(student_logits, torch.sigmoid(teacher_logits))

    def recommendation_loss(
        self,
        embedding_state: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        """汇总三分支 BPR、初始 embedding 正则和可选有向蒸馏。

        Args:
            embedding_state: ``compute_all_embeddings_with_state`` 的完整输出。
            user_ids: batch 用户 ID，形状 ``[B]``。
            pos_item_ids: 正物品 ID，形状 ``[B]``。
            neg_item_ids: 采样负物品 ID，形状 ``[B]``。
            sample_weights: 每个三元组权重，形状 ``[B]``。

        Returns:
            可向三套 embedding 参数回传梯度的标量总损失。
        """

        # 1. 主、社交辅助、交互辅助三个分支都承担推荐排序损失。
        branch_pairs = (
            (embedding_state["user_repr"], embedding_state["item_repr"]),
            (embedding_state["aux_social_user_repr"], embedding_state["aux_social_item_repr"]),
            (embedding_state["aux_rating_user_repr"], embedding_state["aux_rating_item_repr"]),
        )
        ranking_loss = sum(
            self.bpr_loss(
                user_repr=user_repr,
                item_repr=item_repr,
                user_ids=user_ids,
                pos_item_ids=pos_item_ids,
                neg_item_ids=neg_item_ids,
                sample_weights=sample_weights,
            )
            for user_repr, item_repr in branch_pairs
        )

        # 2. 三套独立embedding分别正则，确保所有表都受约束。
        regularization = sum(
            self._sampled_ego_regularization(
                user_embedding,
                item_embedding,
                user_ids,
                pos_item_ids,
                neg_item_ids,
            )
            for user_embedding, item_embedding in (
                (self.user_embedding, self.item_embedding),
                (self.social_user_embedding, self.social_item_embedding),
                (self.rating_user_embedding, self.rating_item_embedding),
            )
        )

        # 3. 默认distill_weight=0；非零时计算三个分支间的六个有向蒸馏项。
        distillation = torch.zeros((), device=user_ids.device, dtype=embedding_state["user_repr"].dtype)
        if self.distill_weight != 0.0:
            branch_logits = [
                self._candidate_scores_for_distillation(
                    user_repr,
                    item_repr,
                    user_ids,
                    pos_item_ids,
                    neg_item_ids,
                )
                for user_repr, item_repr in branch_pairs
            ]
            distillation = sum(
                self._directional_distillation(branch_logits[student], branch_logits[teacher])
                for student in range(3)
                for teacher in range(3)
                if student != teacher
            )

        return ranking_loss + self.reg_weight * regularization + self.distill_weight * distillation

    @torch.no_grad()
    def full_sort_scores(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
    ) -> torch.Tensor:
        """对给定用户与全部物品做矩阵乘法，供Top-K和1+999评估使用。"""

        return user_repr[user_ids] @ item_repr.t()
