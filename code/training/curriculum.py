from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Iterable, Tuple, Set
import math
import torch
from torch.utils.data import Dataset, BatchSampler
import random
import numpy as np
from scipy.stats import norm


import os
import matplotlib.pyplot as plt


EPS = 1e-8


# -----------------------------
# (kept for compatibility, unused now)
# -----------------------------
class IndexedHFDataset(Dataset):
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
    key = obj.lower()
    #print('key', key)
    N = len(dataset)
    r0 = torch.empty(N, dtype=torch.float32)
    r1 = torch.empty(N, dtype=torch.float32)
    for i in range(N):
        s = dataset[i]
        if key == "help" and _has(s, "help_score_0") and _has(s, "help_score_1"):
            r0[i] = float(s["help_score_0"])
            r1[i] = float(s["help_score_1"])
            #print(key, r0[i], r1[i])
        elif key in ("safe", "safety", "harmless") and _has(s, "harm_score_0") and _has(s, "harm_score_1"):
            r0[i] = -float(s["harm_score_0"])
            r1[i] = -float(s["harm_score_1"])
            #print(key, r0[i], r1[i])
        elif key in ("stability") and _has(s, "stability_score_0") and _has(s, "stability_score_1"):
            r0[i] = float(s["stability_score_0"])
            r1[i] = float(s["stability_score_1"])
        elif key in ("solubility") and _has(s, "solubility_score_0") and _has(s, "solubility_score_1"):
            r0[i] = float(s["solubility_score_0"])
            r1[i] = float(s["solubility_score_1"])
        else:
            lab = int(s["labels"][obj])  # 0 => resp_0 preferred
            r0[i], r1[i] = (1.0, -1.0) if lab == 0 else (-1.0, 1.0)
        
    return {"r0": r0, "r1": r1}

def _normalize_then_delta(raw: Dict[str, torch.Tensor]) -> torch.Tensor:
    r0, r1 = raw["r0"], raw["r1"]
    x = torch.cat([r0, r1], dim=0)
    mean = x.mean()
    std = x.std(unbiased=False)
    if std < EPS:
        std = torch.tensor(1.0, dtype=torch.float32)
    r0n = (r0 - mean) / std
    r1n = (r1 - mean) / std
    return r0n - r1n



## the product of delta
#def compute_data_ranking(dataset: Dataset, obj_keys: Sequence[str]) -> List[int]:
#    deltas_per_obj: List[torch.Tensor] = []
#    for obj in obj_keys:
#        raw = _gather_raw_for_objective(dataset, obj)
#        delta = _normalize_then_delta(raw)
#        deltas_per_obj.append(delta)
#    deltas = torch.stack(deltas_per_obj, dim=1)  # [N, k]
#    s_data = torch.prod(deltas, dim=1)          # [N]
#    return torch.argsort(s_data, descending=True).tolist()  # easiest -> hardest


# the abs of delta of the product
def compute_data_ranking(dataset: Dataset, obj_keys: Sequence[str]) -> List[int]:
    """
    Compute data difficulty based on the absolute difference of the products of
    (response objective values minus the smallest normalized value per objective).

    For each pair (response_0, response_1):
        Let r0_i, r1_i be per-objective normalized values for objective i.
        Let min_i = smallest normalized value (after normalization).
        Then:
            p0 = Π_i (r0_i - min_i)
            p1 = Π_i (r1_i - min_i)
            S_data = | p0 - p1 |

    Rank by descending S_data (easiest first).
    """

    # ---- Step 1: collect per-objective normalized scores ----
    all_r0, all_r1 = [], []
    mins_per_obj = []
    for obj in obj_keys:
        raw = _gather_raw_for_objective(dataset, obj)
        r0, r1 = raw["r0"], raw["r1"]

        # normalize before deltas: (x - mean)/std
        x = torch.cat([r0, r1], dim=0)
        mean = x.mean()
        std = x.std(unbiased=False)
        if std < EPS:
            std = torch.tensor(1.0, dtype=torch.float32)
        r0n = (r0 - mean) / std
        r1n = (r1 - mean) / std

        # store
        all_r0.append(r0n)
        all_r1.append(r1n)

        # smallest normalized value (for harm we already flipped sign)
        mins_per_obj.append(min(r0n.min(), r1n.min()))

    # ---- Step 2: compute per-pair products relative to min_i ----
    # stack: [N, k]
    r0n_mat = torch.stack(all_r0, dim=1)
    r1n_mat = torch.stack(all_r1, dim=1)
    mins = torch.tensor(mins_per_obj, dtype=torch.float32).unsqueeze(0)  # [1, k]

    # (r - min)
    r0_shift = r0n_mat - mins
    r1_shift = r1n_mat - mins

    # product across objectives
    p0 = torch.prod(r0_shift, dim=1)  # [N]
    p1 = torch.prod(r1_shift, dim=1)  # [N]

    # ---- Step 3: data difficulty = absolute difference of products ----
    s_data = torch.abs(p0 - p1)  # [N]

    # ---- Step 4: rank descending (easiest first = larger difference) ----
    order = torch.argsort(s_data, descending=True).tolist()
    return order



# ----------------------------------------------------------
# Binning utilities
# ----------------------------------------------------------
def _build_bins_from_rank(rank: List[int], n_bins: int = 10) -> List[List[int]]:
    """
    Split a sorted list (easiest->hardest) into n_bins contiguous bins.
    Returns: list of bins; bin 0 is easiest, bin n-1 is hardest.
    """
    N = len(rank)
    bins: List[List[int]] = []
    for b in range(n_bins):
        start = (N * b) // n_bins
        end = (N * (b + 1)) // n_bins
        bins.append(rank[start:end])
    return bins

def _shuffle_bins_inplace(bins: List[List[int]], rng: random.Random) -> None:
    for b in bins:
        rng.shuffle(b)
        


############### specific to DPO sampler #####################

def minmax_norm(x: torch.Tensor) -> torch.Tensor:
    x_min, x_max = torch.min(x), torch.max(x)
    if (x_max - x_min) < EPS:
        return torch.zeros_like(x)
    return (x - x_min) / (x_max - x_min + EPS)

def compute_scalar_difficulty_from_products(dataset, obj_keys: Sequence[str]) -> List[float]:
    # (same as before) -> returns d in [0,1], 0=easiest
    all_r0, all_r1, mins_per_obj = [], [], []
    for obj in obj_keys:
        raw = _gather_raw_for_objective(dataset, obj)
        r0, r1 = raw["r0"], raw["r1"]
        x = torch.cat([r0, r1], dim=0)
        mean, std = x.mean(), x.std(unbiased=False)
        if std < EPS: std = torch.tensor(1.0, dtype=torch.float32)
        r0n, r1n = (r0 - mean) / std, (r1 - mean) / std
        all_r0.append(r0n); all_r1.append(r1n)
        mins_per_obj.append(min(r0n.min(), r1n.min()))
    r0n_mat = torch.stack(all_r0, dim=1)
    r1n_mat = torch.stack(all_r1, dim=1)
    mins = torch.tensor(mins_per_obj, dtype=torch.float32).unsqueeze(0)
    p0 = torch.prod(r0n_mat - mins, dim=1)
    p1 = torch.prod(r1n_mat - mins, dim=1)
    S = torch.abs(p0 - p1)           # easiness
    Sn = minmax_norm(S)
    d = (1.0 - Sn).clamp(0, 1)       # difficulty
    
    
    # save d and plot d hist
    os.makedirs("plots", exist_ok=True)
    torch.save(d, "plots/d.pt")
    plt.hist(d.cpu().numpy(), bins=50)
    plt.xlabel("difficulty d")
    plt.ylabel("count")
    plt.title("Difficulty Histogram")
    plt.savefig("plots/d_hist.png")
    plt.close()
    
    return d.tolist()


class DPOCurriculumBatchSampler(BatchSampler):
    """
    Self-paced curriculum sampler for DPO (easy -> hard with pacing + adaptivity), NOW WITH REPLACEMENT:

    - Scalar difficulty d[i] ∈ [0,1] (0 = easiest).
    - Competence schedule c(t) = min(1, c0 + (1-c0) * (t^p)) over first T_frac of total epochs.
    - Per-BATCH progress t -> build one gate+taiI distribution:
        * pick kA = ρ*B items from {i | d[i] <= c(t)} uniformly WITH replacement,
        * pick kB = (1-ρ)*B items from all indices with weights exp(-α * relu(d[i]-c(t))) WITH replacement.
    - (Optional) PD gate: keep only items with PD >= τ(t), τ decays over time.
    - Epoch-level reseeding for stochasticity, but NO per-epoch "used" tracking.
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        difficulty: List[float],
        rho: float = 0.6,
        alpha: float = 10.0,
        c0: float = 0.1,
        p: float = 2.0,
        T_frac: float = 0.6,
        pd: Optional[List[float]] = None,
        pd_start_quantile: float = 0.75,
        seed: int = 42,
        num_train_epochs: int = 6,
    ):
        self.N = int(dataset_size)
        self.batch_size = int(batch_size)
        
        ## normailize to gaussian
        #x = np.array(difficulty, dtype=np.float32)
        #ranks = np.argsort(np.argsort(x)).astype(np.float32)
        #cdf_vals = (ranks + 0.5) / len(x)  # avoid 0 or 1 boundaries
        #d_gauss = norm.ppf(cdf_vals)  # now ~ N(0,1)
        
        
        self.d = [max(0.0, min(1.0, float(x))) for x in difficulty] # d_gauss.tolist() #
        self.rho = float(rho)
        self.alpha = float(alpha)
        self.c0 = float(c0)
        self.p = float(p)
        self.T_frac = float(T_frac)
        self._pd = pd[:] if pd is not None else None
        self._pd_q0 = float(pd_start_quantile)

        self._epoch = 0
        self._total_epochs = num_train_epochs
        self._base_seed = int(seed)
        self._rng = random.Random(self._base_seed)

        self._epoch_batches: List[List[int]] = []
        self._built_for_epoch = False
        

    # ----------------- hooks from trainer -----------------
    def set_epoch(self, epoch: int, seed: Optional[int] = None) -> None:
        self._epoch = int(epoch)
        total_epochs = self._total_epochs
        if total_epochs is not None:
            self._total_epochs = max(1, int(total_epochs))
        if seed is not None:
            self._base_seed = int(seed)
        self._rng = random.Random(self._base_seed + self._epoch)
        self._built_for_epoch = False

    def reset_for_new_epoch(self) -> None:
        self._built_for_epoch = False

    # ----------------- pacing / competence -----------------
    def _global_progress_01(self, batch_idx: int, num_batches: int) -> float:
        denom = max(1e-9, self.T_frac * self._total_epochs)
        t = (self._epoch + batch_idx / max(1, num_batches)) / denom
        return max(0.0, min(1.0, t))

    def _competence(self, t01: float) -> float:
        return min(1.0, self.c0 + (1.0 - self.c0) * (t01 ** self.p))

    # ----------------- PD gate (optional) -----------------
    def _pd_threshold(self, epoch0: int) -> Optional[float]:
        if self._pd is None:
            return None
        max_epochs = max(1, int(self.T_frac * self._total_epochs))
        remain = max(0, max_epochs - epoch0)
        frac = remain / max_epochs
        q = max(0.0, self._pd_q0 * frac)
        v = torch.tensor(self._pd, dtype=torch.float32)
        if len(v) == 0:
            return None
        k = max(0, min(len(v) - 1, int(q * (len(v) - 1))))
        return float(torch.sort(v).values[k].item())

    # ----------------- sampling primitives (WITH REPLACEMENT) -----------------
    def _choice_with_replacement(self, candidates: List[int], k: int) -> List[int]:
        if not candidates or k <= 0:
            return []
        return [self._rng.choice(candidates) for _ in range(k)]

    def _weighted_sample_with_replacement(self, weights: List[float], idxs: List[int], k: int) -> List[int]:
        if not idxs or k <= 0:
            return []
        # normalize weights once; allow zeros; if all zeros -> uniform
        Z = sum(weights)
        if Z <= 0.0:
            probs = None
        else:
            probs = [w / Z for w in weights]
        out: List[int] = []
        for _ in range(k):
            if probs is None:
                out.append(self._rng.choice(idxs))
            else:
                r = self._rng.random()
                acc = 0.0
                choice = idxs[-1]
                for i, p in enumerate(probs):
                    acc += p
                    if r <= acc:
                        choice = idxs[i]
                        break
                out.append(choice)
        return out

    # ----------------- plan the epoch -----------------
    def _build_epoch_batches(self):
        N, B = self.N, self.batch_size
        num_batches = max(1, math.ceil(N / max(1, B)))
        all_indices = list(range(N))

        batches: List[List[int]] = []
        tau_pd = self._pd_threshold(self._epoch)

        for b in range(num_batches):
            t01 = self._global_progress_01(b, num_batches)
            c = self._competence(t01)

            # gate set A and full pool
            on_A = [i for i in all_indices if self.d[i] <= c]
            if tau_pd is not None and self._pd is not None:
                on_A = [i for i in on_A if self._pd[i] >= tau_pd]

            kA = min(B, max(0, int(round(self.rho * B))))
            kB = B - kA

            # 1) on-curriculum (uniform WITH replacement)
            take_A = self._choice_with_replacement(on_A, kA)

            # 2) soft tail over full pool (WITH replacement)
            off_B = all_indices
            w = [math.exp(-self.alpha * max(0.0, self.d[i] - c)) for i in off_B]
            take_B = self._weighted_sample_with_replacement(w, off_B, kB)

            batch = take_A + take_B
            if not batch:
                break

            self._rng.shuffle(batch)  # light mix inside batch
            batches.append(batch)

        self._epoch_batches = batches
        self._built_for_epoch = True

    # ----------------- BatchSampler API -----------------
    def __iter__(self):
        if not self._built_for_epoch:
            self._build_epoch_batches()
        for b in self._epoch_batches:
            yield b

    def __len__(self):
        if not self._built_for_epoch:
            return math.ceil(self.N / max(1, self.batch_size))
        return len(self._epoch_batches)
        
        
class GaussianBinnedAlternatingBatchSampler(BatchSampler):
    """
    Alternating (data/model) batch sampler with stochastic bin selection:

    - Both data & model difficulty orders split into n bins (0=easiest ... n-1=hardest).
    - For each BATCH at progress i∈[0,1], compute σ(i) and a Gaussian over bin midpoints.
      All items in the batch are sampled using the SAME bin probabilities for that batch.
    - No replacement across the epoch via a `used` set.
    - If sampled bin is empty, fallback to harder-first bins, then easier bins.
    - Bins reshuffle within-bin every epoch.
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        data_rank: List[int],
        mode: str = "both",           # 'data' | 'model' | 'both'
        n_bins: int = 10,
        sigma0: Optional[float] = None,          # start std dev (not too peaked)
        sigma1: Optional[float] = None,          # end std dev (near-uniform)
        schedule: str = 'linear',     # 'linear' | 'cosine'
        seed: int = 42,
        factor: float = 2.0, 
    ):
        assert mode in {"data", "model", "both"}
        self.N = int(dataset_size)
        self.batch_size = int(batch_size)
        self.mode = mode
        self.n_bins = int(n_bins)
        self.sigma0 = float(self.n_bins*2) if sigma0 is None else float(sigma0)
        self.sigma1 = float((self.n_bins + 4)*2) if sigma1 is None else float(sigma1)
        
        # difficult dist evolving factor after every epoch (towards uniform)
        self.factor = factor
        
        self.schedule = schedule

        # epoch RNG & bins
        self._base_seed = int(seed)
        self._epoch = 0
        self._rng = random.Random(self._base_seed + self._epoch)

        # build/seed data bins now; model bins set per-epoch
        self.data_bins: List[List[int]] = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.data_bins, self._rng)

        self.model_bins: List[List[int]] = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.model_bins, self._rng)

        # cache midpoints m_j = j + 0.5
        self._midpoints = [j + 0.5 for j in range(self.n_bins)]

        self._epoch_batches: List[List[int]] = []
        self._built_for_epoch = False

    # ------------- public hooks -------------
    def set_data_rank(self, data_rank: List[int]) -> None:
        self.data_bins = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.data_bins, self._rng)
        self._built_for_epoch = False

    def set_model_rank(self, model_rank: List[int]) -> None:
        self.model_bins = _build_bins_from_rank(list(model_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.model_bins, self._rng)
        self._built_for_epoch = False

    def set_epoch(self, epoch: int, seed: Optional[int] = None) -> None:
        self._epoch = int(epoch)
        if seed is not None:
            self._base_seed = int(seed)
        self._rng = random.Random(self._base_seed + self._epoch)
        _shuffle_bins_inplace(self.data_bins, self._rng)
        _shuffle_bins_inplace(self.model_bins, self._rng)
        self._built_for_epoch = False

    def reset_for_new_epoch(self) -> None:
        self._built_for_epoch = False

    # ------------- gaussian helpers -------------
    def _sigma_at(self, progress: float) -> float:
        progress = max(0.0, min(1.0, progress))
        if self.schedule == "linear":
            s = progress
        elif self.schedule == "cosine":
            s = 0.5 * (1.0 - math.cos(math.pi * progress))
        else:
            s = progress
        
        multiplier = self.factor**float(self._epoch)
        rt = self.sigma0 * multiplier + (self.sigma1 - self.sigma0) * multiplier * s
        
        return rt

    def _bin_probs(self, sigma: float) -> List[float]:
        # pdf at midpoints; μ=0
        vals = [math.exp(- (m * m) / (2.0 * sigma * sigma)) for m in self._midpoints]
        Z = sum(vals) if sum(vals) > 0 else 1.0
        return [v / Z for v in vals]

    def _sample_bin(self, probs: List[float]) -> int:
        # multinomial 1 draw from probs (size n_bins)
        r = self._rng.random()
        cdf = 0.0
        for j, p in enumerate(probs):
            cdf += p
            if r <= cdf:
                return j
        return self.n_bins - 1

    # ------------- no-replacement helpers -------------
    def _pop_from_pool_unused(
        self,
        bins: List[List[int]],
        target_bin: int,
        used: Set[int],
    ) -> Optional[int]:
        """
        Try to pop an UNUSED index from a target bin; if empty, expand search:
        harder bins first, then easier bins. Skip any indices already in `used`.
        """
        # helper: pop unused from a single bin id
        def _pop_from_single_bin(bid: int) -> Optional[int]:
            if bid < 0 or bid >= self.n_bins:
                return None
            blist = bins[bid]
            # pop until unused or empty
            while blist:
                idx = blist.pop()
                if idx not in used:
                    return idx
            return None

        # 1) target bin
        idx = _pop_from_single_bin(target_bin)
        if idx is not None:
            return idx

        # 2) expand search: harder first, then easier
        for off in range(1, self.n_bins):
            harder = target_bin + off
            idx = _pop_from_single_bin(harder)
            if idx is not None:
                return idx
        for off in range(1, self.n_bins):
            easier = target_bin - off
            idx = _pop_from_single_bin(easier)
            if idx is not None:
                return idx
        return None

    # ------------- build for the epoch -------------
    def _build_epoch_batches(self):
        # local copies to mutate
        data_bins = [list(b) for b in self.data_bins]
        model_bins = [list(b) for b in self.model_bins]

        used: Set[int] = set()
        batches: List[List[int]] = []

        # number of batches planned (ceil)
        num_batches = max(1, math.ceil(self.N / max(1, self.batch_size)))

        for b in range(num_batches):
            if len(used) >= self.N:
                break

            # --- per-batch progress & gaussian probs (SAME for this whole batch) ---
            progress = b / max(1, num_batches - 1)  # 0..1
            sigma = self._sigma_at(progress)
            probs = self._bin_probs(sigma)

            batch: List[int] = []
            turn = 0  # alternate data/model within the batch if mode='both'

            while len(batch) < self.batch_size and len(used) < self.N:
                sampled_bin = self._sample_bin(probs)

                if self.mode == "data":
                    idx = self._pop_from_pool_unused(data_bins, sampled_bin, used)

                elif self.mode == "model":
                    idx = self._pop_from_pool_unused(model_bins, sampled_bin, used)

                else:  # both -> alternate inside the batch
                    if (turn % 2) == 0:
                        idx = self._pop_from_pool_unused(data_bins, sampled_bin, used)
                    else:
                        idx = self._pop_from_pool_unused(model_bins, sampled_bin, used)
                    turn += 1

                if idx is None:
                    # no more available
                    break

                used.add(idx)
                batch.append(idx)

            if batch:
                batches.append(batch)

        self._epoch_batches = batches
        self._built_for_epoch = True

    # ------------- BatchSampler API -------------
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
# Progressive, binned, alternating sampler
# ----------------------------------------------------------
class ProgressiveBinnedAlternatingBatchSampler(BatchSampler):
    """
    Alternates between DATA and MODEL picks, but now:
      - both data and model **orders** are split into 10 bins (0=easiest ... 9=hardest),
      - bins are **shuffled each epoch** (stochastic order within bin),
      - as the epoch progresses, we **bias** sampling toward later bins (harder),
      - no replacement across the epoch.

    schedule: 'linear' or 'cosine'
      - linear: target_bin_index ≈ floor(progress * (n_bins-1))
      - cosine: slower start, steeper end (harder later).
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        data_rank: List[int],
        mode: str = "both",               # 'data' | 'model' | 'both'
        n_bins: int = 10,
        schedule: str = "cosine",         # 'linear' | 'cosine'
        seed: int = 42,
    ):
        assert mode in {"data", "model", "both"}
        assert n_bins >= 1
        self.N = int(dataset_size)
        self.batch_size = int(batch_size)
        self.mode = mode
        self.n_bins = int(n_bins)
        self.schedule = schedule
        self._epoch = 0

        # base RNG for per-epoch shuffles
        self._base_seed = int(seed)
        self._rng = random.Random(self._base_seed)

        # Build data bins from provided data ranking (easiest->hardest)
        self.data_bins: List[List[int]] = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.data_bins, self._rng)

        # Model bins are set per-epoch (initialized to data as placeholder)
        self.model_bins: List[List[int]] = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.model_bins, self._rng)

        self._epoch_batches: List[List[int]] = []
        self._built_for_epoch = False
    
    # --- public hooks ---
    def set_data_rank(self, data_rank: List[int]) -> None:
        """Rebuild data bins from a new data ranking and reshuffle with current epoch RNG."""
        self.data_bins = _build_bins_from_rank(list(data_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.data_bins, self._rng)
        self._built_for_epoch = False  # force rebuild

    def set_model_rank(self, model_rank: List[int]) -> None:
        """Rebuild model bins from a new model ranking and reshuffle with current epoch RNG."""
        self.model_bins = _build_bins_from_rank(list(model_rank), n_bins=self.n_bins)
        _shuffle_bins_inplace(self.model_bins, self._rng)
        self._built_for_epoch = False  # force rebuild

    def set_epoch(self, epoch: int, seed: Optional[int] = None) -> None:
        """Set epoch index (for RNG), reshuffle both data & model bins this epoch."""
        self._epoch = int(epoch)
        if seed is not None:
            self._base_seed = int(seed)
        # re-seed RNG deterministically per epoch
        self._rng = random.Random(self._base_seed + self._epoch)
        # reshuffle per-epoch within-bin orders
        _shuffle_bins_inplace(self.data_bins, self._rng)
        _shuffle_bins_inplace(self.model_bins, self._rng)
        self._built_for_epoch = False

    def reshuffle_bins(self) -> None:
        """Optional: force a reshuffle of both data & model bins with current RNG."""
        _shuffle_bins_inplace(self.data_bins, self._rng)
        _shuffle_bins_inplace(self.model_bins, self._rng)
        self._built_for_epoch = False

    def reset_for_new_epoch(self) -> None:
        self._built_for_epoch = False

    # --- schedule helpers ---
    def _progress_to_bin(self, progress: float) -> int:
        """Map progress in [0,1] to a target bin (0..n_bins-1)."""
        progress = max(0.0, min(1.0, progress))
        if self.schedule == "linear":
            x = progress
        elif self.schedule == "cosine":
            # slow start, steeper finish:  x' = (1 - cos(pi*x)) / 2
            x = 0.5 * (1.0 - math.cos(math.pi * progress))
        else:
            x = progress
        return min(self.n_bins - 1, max(0, int(x * (self.n_bins - 1) + 1e-8)))
        
    def _pop_from_single_bin(self, bin_list: List[int], used: Set[int]) -> Optional[int]:
        """
        Pop one unseen index from this bin (LIFO after shuffle).
        Returns None if the bin has only already-used indices or is empty.
        """
        while bin_list:
            idx = bin_list.pop()           # LIFO: bins are already shuffled
            if idx not in used:
                return idx
        return None

    def _pop_from_bins(self, bins: List[List[int]], target_bin: int, used: Set[int]) -> Optional[int]:
        """
        Try target_bin first; if empty/exhausted, expand outward:
        prefer harder bins first, then easier ones. Skip any 'used' idx.
        """
        # target
        if 0 <= target_bin < self.n_bins:
            got = self._pop_from_single_bin(bins[target_bin], used)
            if got is not None:
                return got

        # expand outward: harder first, then easier
        for offset in range(1, self.n_bins):
            harder = target_bin + offset
            if 0 <= harder < self.n_bins:
                got = self._pop_from_single_bin(bins[harder], used)
                if got is not None:
                    return got
            easier = target_bin - offset
            if 0 <= easier < self.n_bins:
                got = self._pop_from_single_bin(bins[easier], used)
                if got is not None:
                    return got
        return None

    # --- build full epoch plan ---
    def _build_epoch_batches(self):
        # local copies (we’ll mutate them)
        data_bins = [list(b) for b in self.data_bins]
        model_bins = [list(b) for b in self.model_bins]
    
        total_needed = self.N
        picks: List[int] = []  # full epoch sequence of indices, no replacement
        used: Set[int] = set() # global "no put-back" across both axes
    
        for i in range(total_needed):
            progress = i / max(1, total_needed - 1)  # 0..1
            target_bin = self._progress_to_bin(progress)
    
            # Decide whose turn (data/model)
            pick_from_data = (self.mode == "data") or (self.mode == "both" and (i % 2 == 0))
            if self.mode == "model":
                pick_from_data = False
    
            # --- simplified selection: no cross-pool fallback needed ---
            if pick_from_data:
                idx = self._pop_from_bins(data_bins, target_bin, used)
            else:
                idx = self._pop_from_bins(model_bins, target_bin, used)
    
            # If None: no unused indices remain globally -> stop
            if idx is None:
                break
    
            used.add(idx)
            picks.append(idx)
    
        # chunk into batches
        batches: List[List[int]] = []
        for s in range(0, len(picks), self.batch_size):
            batches.append(picks[s : s + self.batch_size])
    
        self._epoch_batches = batches
        self._built_for_epoch = True


    # --- BatchSampler API ---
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
    Shard batches across ranks: rank r yields batches with global batch_idx % world_size == r.
    Works with either Alternating or ProgressiveBinned sampler.
    """
    def __init__(self, base: BatchSampler, rank: int = 0, world_size: int = 1):
        self.base = base
        self.rank = rank
        self.world_size = max(1, int(world_size))

    def __iter__(self):
        it = iter(self.base)
        for i, batch in enumerate(it):
            if (i % self.world_size) == self.rank:
                yield batch

    def __len__(self):
        return (len(self.base) + self.world_size - 1) // self.world_size
