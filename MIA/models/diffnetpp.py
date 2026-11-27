

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ComponentAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_hidden_dim: int) -> None:

        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1, bias=False),
        )

    def forward(self, components: torch.Tensor) -> torch.Tensor:

        scores = self.scorer(components).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (weights * components).sum(dim=1)


class DiffNetPPLayer(nn.Module):

    def __init__(self, embedding_dim: int, attention_hidden_dim: int, dropout: float) -> None:

        super().__init__()
        self.user_self_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.user_interest_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.user_social_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.item_self_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.item_interest_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.user_attention = ComponentAttention(embedding_dim, attention_hidden_dim)
        self.item_attention = ComponentAttention(embedding_dim, attention_hidden_dim)
        self.user_norm = nn.LayerNorm(embedding_dim)
        self.item_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        user_state: torch.Tensor,
        item_state: torch.Tensor,
        social_message_user: torch.Tensor,
        ui_message_user: torch.Tensor,
        ui_message_item: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        next_user, next_item, _, _ = self.forward_with_branches(
            user_state=user_state,
            item_state=item_state,
            social_message_user=social_message_user,
            ui_message_user=ui_message_user,
            ui_message_item=ui_message_item,
        )
        return next_user, next_item

    def forward_with_branches(
        self,
        user_state: torch.Tensor,
        item_state: torch.Tensor,
        social_message_user: torch.Tensor,
        ui_message_user: torch.Tensor,
        ui_message_item: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:


        self_component = self.user_self_projection(user_state)
        social_component = self.user_social_projection(social_message_user)
        interest_component = self.user_interest_projection(ui_message_user)
        user_components = torch.stack([self_component, social_component, interest_component], dim=1)
        fused_user = self.user_attention(user_components)
        next_user = self.user_norm(user_state + self.dropout(fused_user))
        next_user = F.normalize(next_user, p=2, dim=-1)

        social_user = self.user_norm(user_state + self.dropout(self_component + social_component))
        social_user = F.normalize(social_user, p=2, dim=-1)
        behavior_user = self.user_norm(user_state + self.dropout(self_component + interest_component))
        behavior_user = F.normalize(behavior_user, p=2, dim=-1)

        item_components = torch.stack(
            [
                self.item_self_projection(item_state),
                self.item_interest_projection(ui_message_item),
            ],
            dim=1,
        )
        fused_item = self.item_attention(item_components)
        next_item = self.item_norm(item_state + self.dropout(fused_item))
        next_item = F.normalize(next_item, p=2, dim=-1)
        return next_user, next_item, social_user, behavior_user


class DiffNetPPRecommender(nn.Module):

    implementation = "diffnetpp_v1"

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        num_layers: int,
        dropout: float,
        reg_weight: float,
        attention_hidden_dim: int,
    ) -> None:

        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.reg_weight = reg_weight
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.layers = nn.ModuleList(
            [
                DiffNetPPLayer(
                    embedding_dim=embedding_dim,
                    attention_hidden_dim=attention_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:

        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        for layer in self.layers:
            for parameter in layer.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)

    def compute_all_embeddings(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        user_state = self.user_embedding.weight
        item_state = self.item_embedding.weight
        user_states = [user_state]
        item_states = [item_state]
        for layer in self.layers:
            social_message_user = torch.sparse.mm(social_matrix, user_state)
            ui_message_user = torch.sparse.mm(user_to_item, item_state)
            ui_message_item = torch.sparse.mm(item_to_user, user_state)
            user_state, item_state = layer(
                user_state=user_state,
                item_state=item_state,
                social_message_user=social_message_user,
                ui_message_user=ui_message_user,
                ui_message_item=ui_message_item,
            )
            user_states.append(user_state)
            item_states.append(item_state)
        final_user = torch.stack(user_states, dim=0).mean(dim=0)
        final_item = torch.stack(item_states, dim=0).mean(dim=0)
        return final_user, final_item

    def compute_all_embeddings_with_state(
        self,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
    ) -> dict[str, torch.Tensor]:


        user_state = self.user_embedding.weight
        item_state = self.item_embedding.weight
        user_states = [user_state]
        social_user_states = [user_state]
        behavior_user_states = [user_state]
        item_states = [item_state]
        for layer in self.layers:
            social_message_user = torch.sparse.mm(social_matrix, user_state)
            ui_message_user = torch.sparse.mm(user_to_item, item_state)
            ui_message_item = torch.sparse.mm(item_to_user, user_state)
            user_state, item_state, social_user_state, behavior_user_state = layer.forward_with_branches(
                user_state=user_state,
                item_state=item_state,
                social_message_user=social_message_user,
                ui_message_user=ui_message_user,
                ui_message_item=ui_message_item,
            )
            user_states.append(user_state)
            social_user_states.append(social_user_state)
            behavior_user_states.append(behavior_user_state)
            item_states.append(item_state)

        fused_user = torch.stack(user_states, dim=0).mean(dim=0)
        social_user = torch.stack(social_user_states, dim=0).mean(dim=0)
        behavior_user = torch.stack(behavior_user_states, dim=0).mean(dim=0)
        final_item = torch.stack(item_states, dim=0).mean(dim=0)
        return {
            "user_repr": fused_user,
            "item_repr": final_item,
            "social_user_repr": social_user,
            "behavior_user_repr": behavior_user,
        }

    def pair_scores(
        self,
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
        ranking_loss = -F.logsigmoid(pos_scores - neg_scores)
        weighted_loss = (ranking_loss * sample_weights).mean()
        reg_term = (
            user_repr[user_ids].pow(2).sum(dim=-1)
            + item_repr[pos_item_ids].pow(2).sum(dim=-1)
            + item_repr[neg_item_ids].pow(2).sum(dim=-1)
        ).mean()
        return weighted_loss + self.reg_weight * reg_term

    def recommendation_loss(
        self,
        embedding_state: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:

        return self.bpr_loss(
            user_repr=embedding_state["user_repr"],
            item_repr=embedding_state["item_repr"],
            user_ids=user_ids,
            pos_item_ids=pos_item_ids,
            neg_item_ids=neg_item_ids,
            sample_weights=sample_weights,
        )

    @torch.no_grad()
    def full_sort_scores(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
    ) -> torch.Tensor:

        return user_repr[user_ids] @ item_repr.t()
