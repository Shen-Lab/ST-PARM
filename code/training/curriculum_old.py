# code/training/curriculum.py
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Iterable
import math
import torch
from torch.utils.data import Dataset, BatchSampler

EPS = 1e-8


# -----------------------------
# Index-preserving HF wrapper
# -----------------------------
class IndexedHFDataset(Dataset):
    """Wrap a HuggingFace Dataset so __getitem__ returns '_index' for each row."""
    def __init__(self, hf_ds):
        self.hf = hf_ds

    def __len__(self) -> int:
        return self.hf.num_rows

    def __getitem__(self, idx: int) -> Dict:
        item = self.hf[idx]
        item["_index"] = idx
        return item


# ---------------------------------------------------------
# Utilities to read raw scores and normalize per objective
# ---------------------------------------------------------
def _has(sample: Dict, key: str) -> bool:
    return key in sample and sample[key] is not None

def _gather_raw_for_objective(dataset: Dataset, obj: str) -> Dict[str, torch.Tensor]:
    """
    For a single objective, gather raw per-response scores across the FULL train set.
    Returns dict with tensors of shape [N]: {'r0':..., 'r1':...}
      - help:   help_score_0 / help_score_1  (higher better)
      - safe:   -harm_score_0 / -harm_score_1 (higher better)
    If numeric scores are missing for some rows, fall back to labels (+1/-1 oriented).
    """
    key = obj.lower()
    N = len(dataset)
    r0 = torch.empty(N, dtype=torch.float32)
    r1 = torch.empty(N, dtype=torch.float32)

    for i in range(N): ###############
        s = dataset[i]
        if key == "help" and _has(s, "help_score_0") and _has(s, "help_score_1"):
            r0[i] = float(s["help_score_0"])
            r1[i] = float(s["help_score_1"])
        elif key in ("safe", "safety", "harmless") and _has(s, "harm_score_0") and _has(s, "harm_score_1"):
            r0[i] = -float(s["harm_score_0"])  # orient to "higher is better"
            r1[i] = -float(s["harm_score_1"])
        else:
            lab = int(s["labels"][obj])  # 0 => resp_0 preferred
            r0[i], r1[i] = (1.0, -1.0) if lab == 0 else (-1.0, 1.0)

    return {"r0": r0, "r1": r1}


def _normalize_then_delta(raw: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Normalize per objective across training data BEFORE deltas:
      mean/std over BOTH responses for that objective.
      Δ = (r0 - mean)/std - (r1 - mean)/std
    Returns Δ as tensor [N].
    """
    r0, r1 = raw["r0"], raw["r1"]  # [N]
    x = torch.cat([r0, r1], dim=0)  # [2N]
    mean = x.mean()
    std = x.std(unbiased=False)
    if std < EPS:
        std = torch.tensor(1.0, dtype=torch.float32)
    r0n = (r0 - mean) / std
    r1n = (r1 - mean) / std
    return r0n - r1n  # [N]


# ---------------------------------------------------------
# Data difficulty ranking (S_data = PRODUCT of deltas)
# ---------------------------------------------------------
def compute_data_ranking(dataset: Dataset, obj_keys: Sequence[str]) -> List[int]:
    """
    For each objective:
      - gather raw per-response scores across the whole train set,
      - normalize BEFORE deltas,
      - compute Δ_i per sample.
    Then for each sample:
      S_data = ∏_i Δ_i
    Rank by descending S_data (easiest first).
    """
    deltas_per_obj: List[torch.Tensor] = []
    for obj in obj_keys:
        raw = _gather_raw_for_objective(dataset, obj)
        delta = _normalize_then_delta(raw)  # [N]
        deltas_per_obj.append(delta)
    deltas = torch.stack(deltas_per_obj, dim=1)  # [N, k]
    s_data = torch.prod(deltas, dim=1)          # [N]
    return torch.argsort(s_data, descending=True).tolist()


# ----------------------------------------------------------
# Alternating batch sampler (no put-back across the epoch)
# ----------------------------------------------------------
class AlternatingBatchSampler(BatchSampler):
    """
    Build batches by alternating easiest picks:
      data-easiest, model-easiest, data-easiest, model-easiest, ...
    Skip anything already picked earlier in the epoch (no replacement).
    If one list exhausts, keep taking from the other.

    Modes: "data" | "model" | "both"
    """
    def __init__(self, dataset_size: int, batch_size: int, data_rank: List[int], mode: str = "both"):
        assert mode in {"data", "model", "both"}
        self.N = int(dataset_size)
        self.batch_size = int(batch_size)
        self.mode = mode
        self.data_rank = list(data_rank)
        self.model_rank: List[int] = list(data_rank)  # set per-epoch
        self._epoch_batches: List[List[int]] = []
        self._built_for_epoch = False

    def set_model_rank(self, model_rank: List[int]) -> None:
        self.model_rank = list(model_rank)
        self._built_for_epoch = False

    def reset_for_new_epoch(self) -> None:
        self._built_for_epoch = False

    def _build_epoch_batches(self):
        used = set()
        batches: List[List[int]] = []

        p_data = 0
        p_model = 0

        def take_next(rank: List[int], is_data: bool) -> Optional[int]:
            nonlocal p_data, p_model
            ptr = p_data if is_data else p_model
            while ptr < len(rank) and rank[ptr] in used:
                ptr += 1
            if ptr >= len(rank):
                return None
            idx = rank[ptr]
            if is_data:
                p_data = ptr + 1
            else:
                p_model = ptr + 1
            return idx

        while len(used) < self.N:
            batch: List[int] = []
            turn = 0  # even->data first within each batch
            while len(batch) < self.batch_size and len(used) < self.N:
                if self.mode == "data":
                    idx = take_next(self.data_rank, True) or take_next(self.model_rank, False)
                elif self.mode == "model":
                    idx = take_next(self.model_rank, False) or take_next(self.data_rank, True)
                else:
                    if (turn % 2) == 0:
                        idx = take_next(self.data_rank, True) or take_next(self.model_rank, False)
                    else:
                        idx = take_next(self.model_rank, False) or take_next(self.data_rank, True)
                    turn += 1
                if idx is None:
                    break
                if idx in used:
                    continue
                used.add(idx)
                batch.append(idx)
            if not batch:
                break
            batches.append(batch)

        self._epoch_batches = batches
        self._built_for_epoch = True

    def __iter__(self):
        if not self._built_for_epoch:
            self._build_epoch_batches()
        for b in self._epoch_batches:
            yield b

    def __len__(self):
        if not self._built_for_epoch:
            return math.ceil(self.N / max(1, self.batch_size))
        return len(self._epoch_batches)


# ----------------------------------------------------------
# DDP shard wrapper for the batch sampler
# ----------------------------------------------------------
class DistributedAlternatingBatchSampler(BatchSampler):
    """
    Wrap an AlternatingBatchSampler and shard batches across ranks:
      each rank r yields batches with global batch_idx % world_size == r.
    """
    def __init__(self, base: AlternatingBatchSampler, rank: int = 0, world_size: int = 1):
        self.base = base
        self.rank = rank
        self.world_size = max(1, int(world_size))

    def __iter__(self):
        # ensure the base has built identical epoch batches on all ranks
        it = iter(self.base)
        for i, batch in enumerate(it):
            if (i % self.world_size) == self.rank:
                yield batch

    def __len__(self):
        # ceil division of base batches among ranks
        return (len(self.base) + self.world_size - 1) // self.world_size
