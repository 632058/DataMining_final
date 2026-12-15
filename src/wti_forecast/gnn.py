import numpy as np
import torch
from torch import nn


STATE_DIM = 32


class WeightedGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.neighbor_weights = nn.Parameter(torch.empty(STATE_DIM, 16))
        self.self_loop = nn.Parameter(torch.empty(STATE_DIM, 16))
        self.norm = nn.LayerNorm(16)
        nn.init.xavier_uniform_(self.neighbor_weights)
        nn.init.xavier_uniform_(self.self_loop)

    def forward(self, memory, source, destination, weights):
        output = memory @ self.self_loop
        messages = (memory @ self.neighbor_weights)[source] * weights.unsqueeze(-1)
        output.index_add_(0, destination, messages)
        return self.norm(output).relu()


class FullGNN(nn.Module):
    def __init__(self, num_entities):
        super().__init__()
        # Keep the initialization order fixed so the archived seeds are reproducible.
        self.gcn = WeightedGCN()
        self.project = nn.Sequential(nn.Linear(16, STATE_DIM), nn.ReLU(), nn.Dropout(0.1))
        self.context_fusion = nn.Sequential(nn.Linear(STATE_DIM + 1, STATE_DIM), nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(STATE_DIM * 2, 96), nn.ReLU(), nn.Linear(96, 1))
        self.gru = nn.GRUCell(STATE_DIM, STATE_DIM)
        self.node_identity = nn.Embedding(num_entities, STATE_DIM)
        nn.init.normal_(self.node_identity.weight, mean=0.0, std=0.01)
        layer = nn.TransformerEncoderLayer(
            d_model=STATE_DIM, nhead=4, dim_feedforward=STATE_DIM * 2,
            dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, memory, source, destination, weights, daily_count):
        projected = self.project(self.gcn(memory, source, destination, weights))
        context = daily_count.view(1, 1).expand(memory.shape[0], 1)
        fused = self.context_fusion(torch.cat((projected, context), dim=1))
        updated = self.gru(fused, memory) + self.node_identity.weight
        return self.transformer(updated.unsqueeze(0)).squeeze(0)


class OnlineTrainer:
    """Update node memory and reconstruct observed directed pair counts."""

    def __init__(self, num_entities):
        self.num_entities = num_entities
        self.model = FullGNN(num_entities)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0005, weight_decay=1e-4)
        self.loss = nn.PoissonNLLLoss(log_input=True, full=True, reduction="mean")
        self.reset_memory()

    def reset_memory(self):
        self.memory = torch.zeros(self.num_entities, STATE_DIM)
        nn.init.normal_(self.memory, mean=0.0, std=0.01)

    def step(self, rows):
        if rows is None or rows.empty:
            return
        source = torch.tensor(rows.src_id.to_numpy(), dtype=torch.long)
        destination = torch.tensor(rows.dst_id.to_numpy(), dtype=torch.long)
        weights = torch.tensor(rows.log_weight.to_numpy(), dtype=torch.float)
        context = torch.tensor([np.log1p(len(rows))], dtype=torch.float)

        pairs = rows.assign(event_count=np.expm1(rows.log_weight.astype(float)).clip(lower=0))
        pairs = pairs.groupby(["src_id", "dst_id"], as_index=False).event_count.sum()
        pair_source = torch.tensor(pairs.src_id.to_numpy(), dtype=torch.long)
        pair_destination = torch.tensor(pairs.dst_id.to_numpy(), dtype=torch.long)
        observed = torch.tensor(pairs.event_count.to_numpy(), dtype=torch.float)

        self.model.train()
        memory = self.model(self.memory, source, destination, weights, context)
        self.memory = memory.detach()
        predicted = self.model.decoder(
            torch.cat((memory[pair_source], memory[pair_destination]), dim=1)
        ).squeeze(-1)
        loss = self.loss(predicted, observed)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def mean_vector(self, oil_ids):
        states = self.memory[oil_ids].numpy().astype(np.float64)
        return states.mean(axis=0)
