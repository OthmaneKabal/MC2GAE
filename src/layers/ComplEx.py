import torch
from torch import nn


class ComplExDecoder(nn.Module):
    """ComplEx decoder with concatenated real and imaginary components."""

    def __init__(self, num_relations, relation_embedding_dim):
        super().__init__()
        if relation_embedding_dim % 2 != 0:
            raise ValueError(
                "ComplEx requires an even embedding dimension, got "
                f"{relation_embedding_dim}."
            )
        self.relation_embedding = nn.Parameter(
            torch.empty(num_relations, relation_embedding_dim)
        )
        nn.init.xavier_uniform_(
            self.relation_embedding,
            gain=nn.init.calculate_gain("relu"),
        )

    def forward(self, z, edge_index, edge_type):
        head = z[edge_index[0]]
        relation = self.relation_embedding[edge_type]
        tail = z[edge_index[1]]

        head_real, head_imag = head.chunk(2, dim=-1)
        rel_real, rel_imag = relation.chunk(2, dim=-1)
        tail_real, tail_imag = tail.chunk(2, dim=-1)

        return torch.sum(
            head_real * rel_real * tail_real
            + head_imag * rel_real * tail_imag
            + head_real * rel_imag * tail_imag
            - head_imag * rel_imag * tail_real,
            dim=-1,
        )
