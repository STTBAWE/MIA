

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


DESIGN_IMPLEMENTATION = "smia_main_design_v1"


class SocialGCN(nn.Module):

    def __init__(self, num_layers: int) -> None:

        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        self.num_layers = int(num_layers)

    def forward(self, user_embeddings: torch.Tensor, social_matrix: torch.Tensor) -> torch.Tensor:

        states = [user_embeddings]
        state = user_embeddings
        for _ in range(self.num_layers):
            state = torch.sparse.mm(social_matrix, state)
            states.append(state)
        return torch.stack(states, dim=0).mean(dim=0)


class InteractionGCN(nn.Module):

    def __init__(self, num_layers: int) -> None:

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

        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.reg_weight = float(reg_weight)
        self.distill_weight = float(distill_weight)

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.social_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.social_item_embedding = nn.Embedding(num_items, embedding_dim)
        self.rating_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.rating_item_embedding = nn.Embedding(num_items, embedding_dim)

        self.social_encoder = SocialGCN(num_layers=num_layers)
        self.interaction_encoder = InteractionGCN(num_layers=num_layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:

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

        state = self.compute_all_embeddings_with_state(user_to_item, item_to_user, social_matrix)
        return state["user_repr"], state["item_repr"]

    def compute_all_embeddings_with_state(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> dict[str, torch.Tensor]:


        main_social_user = self.social_encoder(self.user_embedding.weight, social_matrix)
        main_behavior_user, main_item = self.interaction_encoder(
            self.user_embedding.weight,
            self.item_embedding.weight,
            user_to_item,
            item_to_user,
        )
        main_user = 0.5 * main_social_user + 0.5 * main_behavior_user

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

        candidates = torch.stack([item_repr[pos_item_ids], item_repr[neg_item_ids]], dim=1)
        return (user_repr[user_ids].unsqueeze(1) * candidates).mean(dim=-1)

    @staticmethod
    def _directional_distillation(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(student_logits, torch.sigmoid(teacher_logits))

    def recommendation_loss(
        self,
        embedding_state: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:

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

        return user_repr[user_ids] @ item_repr.t()
