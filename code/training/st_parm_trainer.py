from pref_arm_trainer import PrefARMTrainer
import torch
from torch import Tensor
from typing import List, Optional

class STParmTrainer(PrefARMTrainer):
    """Smooth-Tchebycheff PARM trainer with optional PARM loss mixing (batch or per-sample), and alpha modes."""

    def __init__(
        self,
        *args,
        tau: float = 0.5,
        ref_point: Optional[List[float]] = None,
        parm_weight: float = 0.0,
        st_weight: float = 1.0,
        st_mode: str = "batch",         # 'batch' or 'per_sample'
        alpha_mode: str = "shared",     # 'shared' or 'per_sample'
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.tau = float(tau)
        self.parm_weight = float(parm_weight)
        self.st_weight = float(st_weight)
        self.st_mode = st_mode
        self.alpha_mode = alpha_mode

        self.obj_keys: List[str] = list(getattr(self.args, "obj_key", []))
        if not self.obj_keys:
            raise ValueError("STParmTrainer requires self.args.obj_key (e.g. ['safe','help']).")
        self.k: int = len(self.obj_keys)

        # ----- robust z registration -----
        if ref_point is None:
            z = [0.0] * self.k
        else:
            if len(ref_point) != self.k:
                raise ValueError(f"--ref_point length {len(ref_point)} must match #objectives {self.k}.")
            z = ref_point

        z_tensor = torch.tensor(z, dtype=torch.float32).unsqueeze(0)  # [1, k]
        self._z_vec = z_tensor  # trainer-local fallback

        m = self.model
        if hasattr(m, "module"):      # DDP/Accelerate
            m = m.module
        if hasattr(m, "get_base_model"):  # PEFT
            try:
                m = m.get_base_model()
            except Exception:
                pass
        try:
            m.register_buffer("_z_vec", z_tensor, persistent=False)
        except Exception:
            pass  # fallback exists

    # ---------------- helpers ----------------

    def _get_z_vec(self, like: torch.Tensor) -> torch.Tensor:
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
        return z.to(device=like.device, dtype=like.dtype)

    def _sample_alpha_shared(self, device: torch.device) -> Tensor:
        """Dirichlet(1,...,1) -> [k], shared across batch."""
        return torch.distributions.Dirichlet(torch.ones(self.k, device=device)).sample()

    def _sample_alpha_per_sample(self, B: int, device: torch.device) -> Tensor:
        """Dirichlet(1,...,1) per-sample -> [B, k]."""
        return torch.distributions.Dirichlet(torch.ones(self.k, device=device)).sample(sample_shape=(B,))

    def _per_objective_losses_matrix(self, model, inputs) -> Tensor:
        """
        Build a [B, k] tensor of per-objective losses WITHOUT reducing over batch.
        Reuses base methods (concatenated_forward + arm_loss) to avoid base edits.
        """
        # single forward (same as base)
        (
            policy_chosen_logps,
            policy_rejected_logps,
            policy_chosen_logits,
            policy_rejected_logits,
        ) = self.concatenated_forward(model, inputs)

        B = policy_chosen_logps.size(0)
        concat_logps = torch.cat(
            [policy_chosen_logps.unsqueeze(1), policy_rejected_logps.unsqueeze(1)], dim=1
        )  # [B, 2]

        per_obj_cols = []
        for obj_idx, obj in enumerate(self.obj_keys):
            chosen_idx = [inputs["labels"][i][obj] for i in range(B)]
            rejected_idx = [1 - inputs["labels"][i][obj] for i in range(B)]
            obj_rej_logps = concat_logps[range(B), rejected_idx]
            obj_chs_logps = concat_logps[range(B), chosen_idx]
            losses, _, _ = self.arm_loss(self.beta_obj[obj_idx], obj_chs_logps, obj_rej_logps)  # [B]
            per_obj_cols.append(losses)  # keep per-sample, no mean()

        # stack columns -> [k, B] then transpose -> [B, k]
        return torch.stack(per_obj_cols, dim=0).transpose(0, 1)

    # --------------- main step ---------------

    def training_step(self, model, inputs):
        model.train()

        # Build per-objective loss matrix [B, k]
        L_mat: Tensor = self._per_objective_losses_matrix(model, inputs).to(model.device).float()
        B = L_mat.size(0)

        # Alpha sampling (shared or per-sample)
        if self.alpha_mode == "per_sample":
            alpha = self._sample_alpha_per_sample(B, model.device)  # [B, k]
        else:
            alpha = self._sample_alpha_shared(model.device)         # [k]
            alpha = alpha.expand(B, -1).contiguous()                # [B, k]

        # PARM (linear) aggregation
        # Choice 0 & 1 both use the same PARM idea; difference is where we reduce.
        # Here we compute per-sample then mean (more faithful and fine for both modes).
        L_parm_ps = torch.sum(alpha * L_mat, dim=1)   # [B]
        L_parm = L_parm_ps.mean()                     # scalar

        # ST aggregation
        z_vec = self._get_z_vec(L_mat)  # [1, k]
        if self.st_mode == "per_sample":
            # Choice 1: ST per-sample
            diff = torch.abs(L_mat - z_vec)          # [B, k]
            scaled = (alpha * diff) / self.tau       # [B, k]
            L_st_b = self.tau * torch.logsumexp(scaled, dim=1)  # [B]
            L_st = L_st_b.mean()                     # scalar
        else:
            # Choice 0: aggregate over batch, then ST
            l_vec = L_mat.mean(dim=0)                # [k]
            z = z_vec.squeeze(0)                     # [k]
            a = alpha[0]                             # [k] (shared or the first row)
            diff = torch.abs(l_vec - z)              # [k]
            scaled = (a * diff) / self.tau           # [k]
            L_st = self.tau * torch.logsumexp(scaled, dim=0)  # scalar

        total = self.parm_weight * L_parm + self.st_weight * L_st

        # (optional) sanity asserts
        # assert L_parm.dim() == 0 and L_st.dim() == 0 and total.dim() == 0

        # Logging (summaries)
        if self.state.global_step % max(1, getattr(self.args, "logging_steps", 50)) == 0:
            to_float = lambda t: float(t.detach().mean().cpu())
            log_payload = {
                "mix/loss_total": to_float(total),
                "mix/loss_parm": to_float(L_parm),
                "mix/loss_st": to_float(L_st),
                "st/tau": self.tau,
                "st/mode": 1 if self.st_mode == "per_sample" else 0,
                "alpha/mode": 1 if self.alpha_mode == "per_sample" else 0,
            }
            if self.st_mode == "per_sample":
                # log mean per-objective loss over batch for readability
                l_vec_mean = L_mat.mean(dim=0)
                for i, (ok, li) in enumerate(zip(self.obj_keys, l_vec_mean)):
                    log_payload[f"obj/{ok}_loss_mean"] = to_float(li)
                    if i >= 3:
                        break
            else:
                for i, (ok, li) in enumerate(zip(self.obj_keys, l_vec)):
                    log_payload[f"obj/{ok}_loss"] = to_float(li)
                    if i >= 3:
                        break
            self.log(log_payload)

        total = total / self.args.gradient_accumulation_steps
        self.accelerator.backward(total)
        return total.detach()
