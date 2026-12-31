"""CPU-compatible copy of the v1 CombinedModel architecture.

The 84 state_dict keys are identical to v1 ``predict/aop_def.py``.  Two sLSTM
``_recurrent_kernel_`` tensors differ in layout: v1 stores ``(4, 32, 128)``
and the vanilla backend stores ``(4, 128, 32)``; ``convert_v1_state_dict``
performs the documented conversion when loading a v1 checkpoint.  The only
other runtime change is the xLSTM sLSTM backend: v1 hardcodes ``"cpu"``,
which xlstm 2.0.2 rejects on this host, so v2 uses the supported
``"vanilla"`` backend.  Architecture and remaining parameter shapes are
unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
from xlstm import (
    FeedForwardConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
)


XLSTM_CONFIG = xLSTMBlockStackConfig(
    mlstm_block=mLSTMBlockConfig(
        mlstm=mLSTMLayerConfig(
            conv1d_kernel_size=4,
            qkv_proj_blocksize=8,
            num_heads=4,
        )
    ),
    slstm_block=sLSTMBlockConfig(
        slstm=sLSTMLayerConfig(
            backend="vanilla",
            num_heads=4,
            conv1d_kernel_size=4,
            bias_init="powerlaw_blockdependent",
        ),
        feedforward=FeedForwardConfig(
            proj_factor=2.0,
            act_fn="gelu",
            dropout=0.5,
        ),
    ),
    context_length=256,
    num_blocks=3,
    embedding_dim=128,
    slstm_at=[1, 2],
)


class SequenceModel(nn.Module):
    def __init__(self, vocab_size=21, seq_length=50):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, XLSTM_CONFIG.embedding_dim, padding_idx=0)
        self.xlstm_stack = xLSTMBlockStack(XLSTM_CONFIG)
        self.seq_length = seq_length

    def forward(self, x):
        return self.xlstm_stack(self.embedding(x))


class MPNNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_features):
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin_node = nn.Linear(in_channels, out_channels)
        self.lin_edge = nn.Linear(edge_features, out_channels)
        self.lin_message = nn.Linear(2 * out_channels + out_channels, out_channels)
        self.lin_update = nn.Linear(2 * out_channels, out_channels)

    def forward(self, x, edge_index, edge_attr):
        x = self.lin_node(x)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        if edge_attr is not None and edge_index.size(1) > edge_attr.size(0):
            self_loop_attr = torch.zeros(
                (x.size(0), edge_attr.size(1)), device=edge_attr.device, dtype=edge_attr.dtype
            )
            edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        if edge_attr is not None:
            edge_embedding = self.lin_edge(edge_attr)
        else:
            edge_embedding = torch.zeros((x_i.size(0), self.out_channels), device=x_i.device)
        return self.lin_message(torch.cat([x_i, edge_embedding, x_j], dim=1))

    def update(self, aggr_out, x):
        return self.lin_update(torch.cat([x, aggr_out], dim=1))


class MPNN(nn.Module):
    def __init__(self, node_features=12, edge_features=3, hidden_size=128, dropout_rate=0.5):
        super().__init__()
        self.conv1 = MPNNConv(node_features, hidden_size, edge_features)
        self.conv2 = MPNNConv(hidden_size, hidden_size, edge_features)
        self.conv3 = MPNNConv(hidden_size, hidden_size, edge_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.relu(self.conv1(x, edge_index, edge_attr))
        x = self.dropout(x)
        x = self.relu(self.conv2(x, edge_index, edge_attr))
        x = self.dropout(x)
        x = self.relu(self.conv3(x, edge_index, edge_attr))
        return torch_geometric.nn.global_mean_pool(x, batch)


class SequencePooling(nn.Module):
    def __init__(self, embedding_dim, pooling_type="attention"):
        super().__init__()
        self.pooling_type = pooling_type
        if pooling_type == "attention":
            self.attention = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.Tanh(),
                nn.Linear(embedding_dim // 2, 1),
            )

    def forward(self, x):
        if self.pooling_type == "max":
            return torch.max(x, dim=1)[0]
        if self.pooling_type == "mean":
            return torch.mean(x, dim=1)
        if self.pooling_type == "attention":
            attn_weights = F.softmax(self.attention(x).squeeze(-1), dim=1)
            return torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        raise ValueError(f"Unknown pooling type: {self.pooling_type}")


class HierarchicalFusion(nn.Module):
    def __init__(self, seq_dim=128, graph_dim=128, hidden_dim=128, dropout_rate=0.5):
        super().__init__()
        self.seq_pooling = SequencePooling(seq_dim, pooling_type="attention")
        self.seq_proj = nn.Linear(seq_dim, hidden_dim)
        self.graph_proj = nn.Linear(graph_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

    def forward(self, seq_features, graph_features):
        pooled_seq = self.seq_pooling(seq_features)
        return self.fusion(
            torch.cat([self.seq_proj(pooled_seq), self.graph_proj(graph_features)], dim=1)
        )


class CombinedModel(nn.Module):
    def __init__(self, fusion_hidden_dim=128, dropout_rate=0.5):
        super().__init__()
        self.sequence_model = SequenceModel()
        self.graph_model = MPNN()
        self.fusion_module = HierarchicalFusion()
        self.fc1 = nn.Linear(fusion_hidden_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, sequences, x, edge_index, edge_attr, batch):
        seq_features = self.sequence_model(sequences)
        graph_features = self.graph_model(x, edge_index, edge_attr, batch)
        pooled_seq = self.fusion_module.seq_pooling(seq_features)
        fused_features = self.fusion_module(seq_features, graph_features)
        x = self.fc1(fused_features)
        x = self.relu(x)
        x = self.fc2(x)
        last_hidden = self.relu(x)
        x = self.dropout(last_hidden)
        outputs = self.sigmoid(self.fc3(x))
        return seq_features, pooled_seq, graph_features, fused_features, last_hidden, outputs
