from __future__ import annotations
# code/training/st_parm_trainer.py
from trl import DPOTrainer
import torch, random
from torch import Tensor
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import torch.nn.functional as F
import torch.nn as nn
from transformers import PreTrainedModel
from scipy.stats import dirichlet


from typing import List, Optional


from pref_arm_trainer import PrefARMTrainer ######

class STParmTrainer(PrefARMTrainer):
    """Smooth-Tchebycheff PARM trainer with optional PARM loss mixing."""

    def __init__(
        self,
        *args,
        tau: float = 0.5,
        ref_point: Optional[List[float]] = None,
        parm_weight: float = 0.0,   # <-- default 0.0 as requested
        st_weight: float = 1.0,     # you can set this too; typically 1.0
        **kwargs,
    ):
        """
        Args:
            tau: smoothing parameter τ in the STCH aggregator.
            ref_point: list z_i (len == #objectives). If None, zeros are used.
            parm_weight: scalar weight on original PARM (linear) loss.
            st_weight: scalar weight on ST-PARM (Smooth-Tchebycheff) loss.
        """
        super().__init__(*args, **kwargs)

        self.tau: float = float(tau)
        self.parm_weight: float = float(parm_weight)
        self.st_weight: float = float(st_weight)

        self.obj_keys: List[str] = list(getattr(self.args, "obj_key", []))
        if not self.obj_keys:
            raise ValueError(
                "STParmTrainer requires self.args.obj_key (e.g. ['safe','help']). "
                "This is usually set in the train_* script when loading the dataset."
            )
        self.k: int = len(self.obj_keys)

        # reference point z
        if ref_point is None:
            z = [0.0] * self.k
        else:
            if len(ref_point) != self.k:
                raise ValueError(
                    f"--ref_point length {len(ref_point)} must match #objectives {self.k}. "
                    f"Objectives: {self.obj_keys}"
                )
            z = ref_point

        z_tensor = torch.tensor(z, dtype=torch.float32).unsqueeze(0)  # [1, k]
        # Always keep a trainer-local copy as final fallback
        self._z_vec = z_tensor

        # Try to register on the *base* nn.Module so it moves with Accelerate/DDP/PEFT
        m = self.model
        if hasattr(m, "module"):              # DDP / Accelerate wraps
            m = m.module
        if hasattr(m, "get_base_model"):      # PEFT wraps
            try:
                m = m.get_base_model()
            except Exception:
                pass
        try:
            m.register_buffer("_z_vec", z_tensor, persistent=False)
        except Exception:
            pass  # trainer-local copy covers us

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    def _sample_alpha(self, device: torch.device) -> Tensor:
        """Sample alpha ~ Dirichlet(1,...,1) on the simplex Δ_{k-1}."""
        return torch.distributions.Dirichlet(torch.ones(self.k, device=device)).sample()

    def _get_per_objective_losses(self, inputs) -> Tensor:
        """
        Return a 1D tensor l_vec of shape [k] with per-objective losses
        in the same order as self.obj_keys.

        If your PrefARMTrainer uses a different method name, change it below.
        """
        # Prefer a clear helper if you added one; otherwise try common names.
        for attr in [
            "compute_per_objective_losses",  # <--- ideal if you expose this
            "_compute_per_objective_losses",
            "compute_objective_losses",
            "_compute_objective_losses",
            "losses_per_objective",
        ]:
            if hasattr(self, attr):
                l = getattr(self, attr)(inputs)  # type: ignore[attr-defined]
                # Accept dict / list / tensor
                if isinstance(l, dict):
                    return torch.stack([l[k] for k in self.obj_keys], dim=0)
                if isinstance(l, (list, tuple)):
                    return torch.stack(list(l), dim=0)
                if isinstance(l, torch.Tensor):
                    return l if l.dim() > 0 else l.unsqueeze(0)
                raise TypeError(
                    f"{attr} returned unsupported type {type(l)}; "
                    "return a dict[str->Tensor] or Tensor/list of length k."
                )

        raise NotImplementedError(
            "Could not find a per-objective loss method on PrefARMTrainer. "
            "Expose one (e.g., def compute_per_objective_losses(self, inputs) -> Tensor[k])."
        )

    # -------------------------------------------------------------------------
    # Core training step: compute l_vec, then L_parm, L_st, mix by weights.
    # -------------------------------------------------------------------------
    def training_step(self, model, inputs):
        model.train()

        # 1) Per-objective losses (same computation as your base trainer)
        l_vec: Tensor = self._get_per_objective_losses(inputs).to(model.device).float()  # [k]

        # 2) Sample alpha over objectives
        alpha: Tensor = self._sample_alpha(model.device)  # [k]

        # 3) Original PARM aggregation (linear)
        L_parm = torch.sum(alpha * l_vec)

        # 4) ST-PARM aggregation (Smooth Tchebycheff)
        z_vec = self._get_z_vec(l_vec)
        if z_vec.dim() == 2 and z_vec.size(0) == 1:
            z_vec = z_vec.squeeze(0)  # [k]

        diff = torch.abs(l_vec - z_vec)                # [k]
        scaled = (alpha * diff) / self.tau            # [k]
        L_st = self.tau * torch.logsumexp(scaled, dim=0)  # scalar

        # 5) Mix losses
        total = self.parm_weight * L_parm + self.st_weight * L_st

        # 6) Optional logging
        if self.state.global_step % max(1, getattr(self.args, "logging_steps", 50)) == 0:
            to_float = lambda t: float(t.detach().mean().cpu())
            log_payload = {
                "mix/loss_total": to_float(total),
                "mix/loss_parm": to_float(L_parm),
                "mix/loss_st": to_float(L_st),
                "mix/parm_weight": self.parm_weight,
                "mix/st_weight": self.st_weight,
                "st/tau": self.tau,
            }
            # Log first few components for readability
            for i, (ok, li) in enumerate(zip(self.obj_keys, l_vec)):
                log_payload[f"obj/{ok}_loss"] = to_float(li)
                if i >= 3:
                    break
            for i, (ok, ai) in enumerate(zip(self.obj_keys, alpha)):
                log_payload[f"alpha/{ok}"] = to_float(ai)
                if i >= 3:
                    break
            self.log(log_payload)

        # 7) Backward (HF Trainer expects normalization when doing manual loss aggregation)
        total = total / self.args.gradient_accumulation_steps
        self.accelerator.backward(total)
        return total.detach()

    def _get_z_vec(self, like: torch.Tensor) -> torch.Tensor:
        """Fetch z buffer safely from model/trainer; fall back to zeros."""
        m = self.model
        if hasattr(m, "module"):
            m = m.module
        z = getattr(m, "_z_vec", None)

        if z is None and hasattr(m, "get_base_model"):
            try:
                z = getattr(m.get_base_model(), "_z_vec", None)
            except Exception:
                z = None

        if z is None:
            z = getattr(self, "_z_vec", None)

        if z is None:
            z = torch.zeros((1, self.k), dtype=like.dtype, device=like.device)
            print("Warning: z_vec not found; using zeros.")

        return z.to(device=like.device, dtype=like.dtype)

