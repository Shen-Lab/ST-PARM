# code/training/st_parm_trainer.py
from pref_arm_trainer import PrefARMTrainer
import torch
import torch.distributed as dist
from torch import Tensor
from typing import List, Optional, Dict
from torch.utils.data import DataLoader, BatchSampler
from transformers import TrainerCallback
from curriculum import GaussianBinnedAlternatingBatchSampler, ProgressiveBinnedAlternatingBatchSampler, DistributedAlternatingBatchSampler


class _CurriculumCallback(TrainerCallback): ##################### [here]
    """Recompute (EMA-smoothed) model easiness rank once per epoch and rebuild batch order."""

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer  # more robust than self.trainer
        
        trainer._refresh_curriculum(epoch_idx=0)  # set epoch seed, reshuffle, set model bins
        return control

    def on_epoch_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
            
        epoch = int(state.epoch) if state.epoch is not None else 0
        trainer._refresh_curriculum(epoch_idx=epoch)
        return control


class STParmTrainer(PrefARMTrainer):
    """
    ST-PARM trainer with curriculum:
      - Normalize per objective BEFORE deltas; S_data = product of deltas (computed in curriculum.py).
      - Per-batch alternation (data/model) without replacement across epoch.
      - Model easiness rank recomputed ONLY once per epoch.
      - EMA on model difficulty across epochs; DDP-aware broadcast/sharding.
    """

    def __init__(
        self,
        *args,
        tau: float = 0.5,
        ref_point: Optional[List[float]] = None,
        parm_weight: float = 0.0,
        st_weight: float = 1.0,
        st_mode: str = "batch",
        alpha_mode: str = "shared",
        # curriculum
        curriculum_mode: str = "none",  # "none"|"data"|"model"|"both"
        batch_sampler: Optional[BatchSampler] = None,
        model_diff_ema: float = 0.8,    # <--- NEW: EMA smoothing factor

        score_regularization: bool = False,
        lambda_score_reg: float = 20.0,

        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.tau = float(tau)
        self.parm_weight = float(parm_weight)
        self.st_weight = float(st_weight)
        self.st_mode = st_mode
        self.alpha_mode = alpha_mode

        self.curriculum_mode = curriculum_mode
        self._base_batch_sampler = batch_sampler        # base (global) sampler
        self._ddp_batch_sampler = None                  # sharded view built in get_train_dataloader
        self.model_diff_ema = float(model_diff_ema)
        self._ema_values: Optional[torch.Tensor] = None # length = N, CPU tensor

        # [!!!]
        self.score_regularization = score_regularization
        self.lambda_score_reg = lambda_score_reg

        if self.curriculum_mode != "none":
            cb = _CurriculumCallback()
            cb.trainer = self            # <-- attach the trainer explicitly
            self.add_callback(cb)
            #self.add_callback(_CurriculumCallback())

        # keep labels/_index
        self.data_collator = self._wrap_collator(self.data_collator)

        self.obj_keys: List[str] = list(getattr(self.args, "obj_key", []))
        if not self.obj_keys:
            raise ValueError("STParmTrainer requires self.args.obj_key")
        self.k: int = len(self.obj_keys)

        # register ref point z
        z = [0.0] * self.k if ref_point is None else ref_point
        if len(z) != self.k:
            raise ValueError(f"--ref_point length {len(z)} must equal #objectives {self.k}.")
        z_tensor = torch.tensor(z, dtype=torch.float32).unsqueeze(0)
        self._z_vec = z_tensor
        m = self.model
        if hasattr(m, "module"):
            m = m.module
        if hasattr(m, "get_base_model"):
            try: m = m.get_base_model()
            except Exception: pass
        try: m.register_buffer("_z_vec", z_tensor, persistent=False)
        except Exception: pass

    # ---------- collator wrapper ----------
    def _wrap_collator(self, base_collator):
        def _collate(batch: List[Dict]):
            labels_list = [ex["labels"] for ex in batch]
            idx_list = [ex["_index"] for ex in batch]
            out = base_collator(batch)
            out["labels"] = labels_list
            out["_index"] = torch.tensor(idx_list, dtype=torch.long)
            return out
        return _collate

    # ---------- dataloader override (DDP-sharded batches) ----------
    def get_train_dataloader(self) -> DataLoader:
        if self.curriculum_mode == "none" or self._base_batch_sampler is None:
            return super().get_train_dataloader()

        
        world = self.accelerator.num_processes
        rank = self.accelerator.process_index
        # Wrap the global sampler with a DDP sharder so each rank sees disjoint batches
        self._ddp_batch_sampler = DistributedAlternatingBatchSampler(
            base=self._base_batch_sampler, rank=rank, world_size=world
        )
        return DataLoader(
            self.train_dataset,
            batch_sampler=self._ddp_batch_sampler,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            collate_fn=self.data_collator,
        )

    # ---------- helpers ----------
    def _get_z_vec(self, like: torch.Tensor) -> torch.Tensor:
        m = self.model
        if hasattr(m, "module"):
            m = m.module
        z = getattr(m, "_z_vec", None)
        if z is None and hasattr(m, "get_base_model"):
            try: z = getattr(m.get_base_model(), "_z_vec", None)
            except Exception: z = None
        if z is None:
            z = getattr(self, "_z_vec", None)
        if z is None:
            z = torch.zeros((1, self.k), dtype=like.dtype, device=like.device)
        return z.to(device=like.device, dtype=like.dtype)

    def _sample_alpha_shared(self, device: torch.device) -> Tensor:
        conc = torch.full((self.k,), self.pref_sample_p, device=device)
        return torch.distributions.Dirichlet(conc).sample()

    def _fixed_alpha(self, device: torch.device) -> Tensor:
        return torch.full((self.k,), 1.0 / self.k, device=device)

    def _per_objective_losses_matrix(self, model, inputs) -> Tensor:
        (
            policy_chosen_logps,
            policy_rejected_logps,
            policy_chosen_logits,
            policy_rejected_logits,
        ) = self.concatenated_forward(model, inputs)
        B = policy_chosen_logps.size(0)
        concat = torch.cat([policy_chosen_logps.unsqueeze(1), policy_rejected_logps.unsqueeze(1)], dim=1)  # [B,2]
        cols = []
        for j, obj in enumerate(self.obj_keys):
            chosen_idx = [inputs["labels"][i][obj] for i in range(B)]
            rejected_idx = [1 - inputs["labels"][i][obj] for i in range(B)]
            rej = concat[range(B), rejected_idx]
            chs = concat[range(B), chosen_idx]
            losses, _, _ = self.arm_loss(self.beta_obj[j], chs, rej)  # [B]

            if self.score_regularization:
                losses_bar, _, _ = self.arm_loss(self.beta_obj[j], rej, chs)
                # chosen reward
                chosen_reward = [inputs[f"{obj}_score_{chosen_idx[i]}"][i] for i in range(B)] # [B]
                rejected_reward = [inputs[f"{obj}_score_{rejected_idx[i]}"][i] for i in range(B)] # [B]
                # losses = sigma(chosen_reward - rejected_reward) * losses + (1 - sigma(chosen_reward - rejected_reward)) * losses_bar
                score_diff = torch.tensor(chosen_reward, device=losses.device) - torch.tensor(rejected_reward, device=losses.device)
                # ensure beta scaling consistency
                score_diff = self.lambda_score_reg * score_diff #1/self.beta_obj[j] * score_diff
                sigma = torch.sigmoid(score_diff)
                losses = sigma * losses + (1 - sigma) * losses_bar
                
            cols.append(losses)
        return torch.stack(cols, dim=0).transpose(0, 1)  # [B,k]

    # ---------- training step ----------
    def training_step(self, model, inputs):
        model.train()
        alpha_for_model = self._fixed_alpha(model.device) if self.pref_sample_p == 0.0 \
                          else self._sample_alpha_shared(model.device)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if 'pref_vec' in n:
                    p.data = alpha_for_model.to(p.device, dtype=p.dtype)
                    p.requires_grad = False

        L_mat: Tensor = self._per_objective_losses_matrix(model, inputs).to(model.device).float()  # [B,k]
        B = L_mat.size(0)
        alpha_batch = alpha_for_model.expand(B, -1)

        # PARM aggregation
        L_parm_ps = torch.sum(alpha_batch * L_mat, dim=1)  # [B]
        L_parm = L_parm_ps.mean()

        # ST aggregation
        z_vec = self._get_z_vec(L_mat)
        if self.st_mode == "per_sample":
            diff = torch.abs(L_mat - z_vec)
            L_st = self.tau * torch.logsumexp((alpha_batch * diff) / self.tau, dim=1).mean()
        else:
            l_vec = L_mat.mean(dim=0)
            z = z_vec.squeeze(0)
            a = alpha_batch[0]
            diff = torch.abs(l_vec - z)
            L_st = self.tau * torch.logsumexp((a * diff) / self.tau, dim=0)

        total = self.parm_weight * L_parm + self.st_weight * L_st
        total = total / self.args.gradient_accumulation_steps
        self.accelerator.backward(total)
        
        ############## print indices ##############
        rank = self.accelerator.process_index     # 0..world_size-1
        step = int(self.state.global_step)
        try:
            idxs = inputs["_index"].detach().cpu().tolist()  # comes from collator
        except Exception:
            idxs = None
        # Use plain print (not accelerator.print) so EVERY rank prints.
        print(f"[rank={rank}] step={step} batch_indices={idxs}", flush=True)
        # Optional: sync to keep logs grouped (slows training)
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        except Exception:
            pass
        ############## print indices ##############
        
        return total.detach()
        
    
    '''
    # ---------- per-epoch refresh (EMA + broadcast + rebuild) ----------
    @torch.no_grad()
    def _compute_model_easiness_rank_epoch(self) -> List[int]:
        """
        Compute per-sample scalar loss ONCE (eval, no grad), then apply EMA across epochs:
           ema = m * ema + (1-m) * current
        Rank ascending (smaller = easier).
        Done on rank 0 and broadcast to all ranks.
        """
        world = self.accelerator.num_processes
        rank = self.accelerator.process_index

        # Only rank 0 computes the vector of current losses
        if rank == 0:
            self.model.eval()
            device = self.accelerator.device
            loader = DataLoader(
                self.train_dataset,
                batch_size=max(1, self.args.per_device_eval_batch_size or self.args.per_device_train_batch_size),
                shuffle=False,
                drop_last=False,
                num_workers=0,
                pin_memory=True,
                collate_fn=self.data_collator,
            )
            k = self.k
            alpha_equal = torch.full((1, k), 1.0 / k, device=device)
            N = len(self.train_dataset)
            current = torch.empty(N, dtype=torch.float32, device='cpu')
            for batch in loader:
                for kk, vv in batch.items():
                    if isinstance(vv, torch.Tensor):
                        batch[kk] = vv.to(device)
                L_mat = self._per_objective_losses_matrix(self.model, batch).float()  # [B,k]
                B = L_mat.size(0)
                alpha = alpha_equal.expand(B, -1)
                scalar = torch.sum(alpha * L_mat, dim=1).detach().cpu()  # [B]
                idxs = batch["_index"].tolist()
                current[idxs] = scalar

            # EMA across epochs (CPU tensor)
            if self._ema_values is None:
                self._ema_values = current.clone()
            else:
                m = self.model_diff_ema
                self._ema_values = m * self._ema_values + (1.0 - m) * current

            # Rank by EMA-smoothed losses (ascending -> easiest first)
            order = torch.argsort(self._ema_values, descending=False).to(torch.int64)
        else:
            order = torch.empty(len(self.train_dataset), dtype=torch.int64)

        # Broadcast the global order to all ranks
        if world > 1:
            if dist.get_backend() is None:
                # If accelerate in non-initialized dist mode, just return local
                return order.tolist()
            dist.broadcast(order, src=0)

        return order.tolist()
    
    '''
    
    @torch.no_grad()
    def _compute_model_easiness_rank_epoch(self) -> List[int]:
        """
        Compute per-sample scalar loss ONCE (eval, no grad), then apply EMA across epochs:
           ema = m * ema + (1.0 - m) * current
        Rank ascending (smaller = easier).
        This version uses replicated computation on all ranks to avoid a final broadcast.
        """
        self.model.eval()

        # 1. Use the trainer's internal method to get a distributed evaluation dataloader.
        eval_loader = self.get_eval_dataloader(self.train_dataset)

        # 2. Each GPU computes losses for its shard of the data.
        local_losses = []
        local_indices = []
        k = self.k
        alpha_equal = torch.full((1, k), 1.0 / k, device=self.accelerator.device)
        
        with torch.no_grad():
            for batch in eval_loader:
                L_mat = self._per_objective_losses_matrix(self.model, batch).float()
                B = L_mat.size(0)
                alpha = alpha_equal.expand(B, -1)
                scalar_losses = torch.sum(alpha * L_mat, dim=1)
                
                local_losses.append(scalar_losses)
                local_indices.append(batch["_index"])
        
        self.accelerator.wait_for_everyone()
        
        # 3. Gather results from all GPUs. After this, every process has the complete data.
        gathered_losses = self.accelerator.gather_for_metrics(torch.cat(local_losses))
        gathered_indices = self.accelerator.gather_for_metrics(torch.cat(local_indices))
        
        self.accelerator.wait_for_everyone()

        # 4. All processes assemble the full results and compute the identical final ranking.
        #    The 'if is_main_process' block is removed to enable replicated computation.
        N = len(self.train_dataset)
        current = torch.empty(N, dtype=torch.float32, device='cpu')
        
        # Place gathered results into the full tensor.
        current[gathered_indices.cpu()] = gathered_losses.cpu()

        # EMA across epochs. Each process updates its own copy of the EMA state.
        if self._ema_values is None:
            self._ema_values = current.clone()
        else:
            m = self.model_diff_ema
            self._ema_values = m * self._ema_values + (1.0 - m) * current

        # Rank by EMA-smoothed losses. The result 'order' is now identical on all processes.
        order = torch.argsort(self._ema_values, descending=False).to(torch.int64)
        
        # 5. The broadcast is no longer needed, as 'order' is identical everywhere.
        return order.tolist()

    def _refresh_curriculum(self, epoch_idx: int): ##################### [here]
        print("in _refresh_curriculum")
        
        
        
        if self.curriculum_mode == "none" or self._base_batch_sampler is None:
            return
    
        # 1) set epoch first so the sampler's RNG (and shuffles) change this epoch
        if hasattr(self._base_batch_sampler, "set_epoch"):
            self._base_batch_sampler.set_epoch(epoch_idx, seed=getattr(self.args, "seed", 42))
    
        # 2) (re)compute model difficulty order and rebuild + reshuffle model bins
        if self.curriculum_mode in {"model", "both"}:
            model_rank = self._compute_model_easiness_rank_epoch()
            if hasattr(self._base_batch_sampler, "set_model_rank"):
                self._base_batch_sampler.set_model_rank(model_rank)
    
        # 3) force rebuild for the epoch with the new shuffled bins
        self._base_batch_sampler.reset_for_new_epoch()
        

