import random

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data import MEAN_COLUMNS
from .gnn import OnlineTrainer
from .graph_data import GraphData


WARMUP_START = pd.Timestamp("2015-04-01")
REPLAY_START = pd.Timestamp("2018-01-01")
WARMUP_EPOCHS = 5


def replay_graph(database, mapping, seed):
    graph = GraphData(database, mapping)
    warmup = [idx for day, idx in graph.dates if WARMUP_START <= day < REPLAY_START]
    replay = [(day, idx) for day, idx in graph.dates if day >= REPLAY_START]
    if not warmup or not replay:
        raise ValueError("GDELT inputs must cover both warmup and replay")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    trainer = OnlineTrainer(graph.num_entities)
    vectors = []
    with graph.connect() as connection:
        for epoch in range(WARMUP_EPOCHS):
            trainer.reset_memory()
            for index in tqdm(warmup, desc=f"Seed {seed} warmup {epoch + 1}/{WARMUP_EPOCHS}", leave=False):
                trainer.step(graph.snapshot(connection, index))
        trainer.reset_memory()
        for _, index in tqdm(replay, desc=f"Seed {seed} graph replay"):
            trainer.step(graph.snapshot(connection, index))
            vectors.append(trainer.mean_vector(graph.oil_ids))
    dates = pd.DatetimeIndex([day for day, _ in replay], name="date")
    return pd.DataFrame(vectors, index=dates, columns=MEAN_COLUMNS)
