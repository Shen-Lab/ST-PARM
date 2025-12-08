# import os
# import re
# import json
# from pathlib import Path
# from typing import List, Dict

# # === set your eval_protein root ===
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele3/parm_prollama_staSol_r4_r2_4_alpha8_ep1_bs32_pdbs2_p0.5_crossCluster/eval_protein")
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep1_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster/eval_protein")
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele4/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster/eval_protein")

# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts/parm_prollama_staSol_r4_r2_4_alpha8_ep3_bs32_pdbs2_p0.5_crossCluster/eval_protein")
# #ROOT = Path("code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_multinode4x2A100/eval_protein")
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg/eval_protein")
# #ROOT = Path("code/ckpts_sele/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep6_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_dataChoiceinCluster/eval_protein")
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_40.0/eval_protein")
# #ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_5.0/eval_protein")
# ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele3/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_10.0/eval_protein")
# # reward levels to assemble separately (extend if you add more)
# REWARD_SUFFIXES = ["1.0"]

# # Regex helpers
# WEIGHT_DIR_RE = re.compile(r"aStab(?P<stab>[0-9.]+)_aSol(?P<sol>[0-9.]+)$")
# PROMPT_SEQ_RE = re.compile(r"Seq=<([^>]*)")   # capture after 'Seq=<' up to '>'
# RESP_SEQ_RE   = re.compile(r"([^>]*)")        # capture everything before first '>'

# def load_json_either(path: Path) -> List[Dict]:
#     with path.open("r") as f:
#         data = f.read().strip()
#     try:
#         obj = json.loads(data)
#         if isinstance(obj, list):
#             return obj
#         if isinstance(obj, dict):
#             # uncommon: dict wrapper
#             return obj.get("data", [])
#         return []
#     except json.JSONDecodeError:
#         items = []
#         for line in data.splitlines():
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 items.append(json.loads(line))
#             except json.JSONDecodeError:
#                 pass
#         return items

# def extract_prompt_prefix(prompt: str) -> str:
#     m = PROMPT_SEQ_RE.search(prompt or "")
#     seq = m.group(1) if m else ""
#     return normalize_seq(seq)

# def extract_response_suffix(response: str) -> str:
#     m = RESP_SEQ_RE.match(response or "")
#     seq = m.group(1) if m else ""
#     return normalize_seq(seq)

# def normalize_seq(seq: str) -> str:
#     # letters only, uppercased
#     return "".join(ch for ch in (seq or "") if ch.isalpha()).upper()

# def write_fasta(lines: List[str], out_path: Path):
#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     with out_path.open("w") as f:
#         f.write("\n".join(lines) + ("\n" if lines else ""))

# def assemble_from_json(json_path: Path, stab: str, sol: str) -> List[str]:
#     lines = []
#     entries = load_json_either(json_path)
#     for i, e in enumerate(entries):
#         uid = e.get("uid", i)
#         prefix = extract_prompt_prefix(e.get("prompt", ""))
#         suffix = extract_response_suffix(e.get("response", ""))
#         if not prefix and not suffix:
#             continue
#         full_seq = prefix + suffix
#         header = f">{uid}_{stab}stab_{sol}sol"
#         lines += [header, full_seq]
#     return lines

# def main():
#     if not ROOT.exists():
#         raise SystemExit(f"Root not found: {ROOT}")

#     # global collectors per reward
#     global_lines = {r: [] for r in REWARD_SUFFIXES}

#     # iterate weight dirs
#     for weight_dir in sorted([p for p in ROOT.iterdir() if p.is_dir() and WEIGHT_DIR_RE.search(p.name)]):
#         m = WEIGHT_DIR_RE.search(weight_dir.name)
#         stab, sol = m.group("stab"), m.group("sol")

#         # search under results subdirs (e.g., results/PROLLAMA_*/generation_wRewardX.json)
#         results_dirs = list((weight_dir / "results").rglob("*")) if (weight_dir / "results").exists() else []
#         # include the results root itself
#         if (weight_dir / "results").exists():
#             results_dirs.append(weight_dir / "results")

#         for reward in REWARD_SUFFIXES:
#             # find files exactly matching the reward level
#             matched = []
#             for d in results_dirs:
#                 if d.is_dir():
#                     cand = d / f"generation_wReward{reward}.json"
#                     if cand.exists():
#                         matched.append(cand)

#             # collect and write per-weight fasta
#             per_weight_lines: List[str] = []
#             for jp in sorted(matched):
#                 per_weight_lines.extend(assemble_from_json(jp, stab, sol))

#             if per_weight_lines:
#                 out_fasta = weight_dir / "results" / f"sequences_wReward{reward}.fasta"
#                 write_fasta(per_weight_lines, out_fasta)
#                 # append to global
#                 global_lines[reward].extend(per_weight_lines)

#     # write global per-reward FASTAs at root
#     for reward in REWARD_SUFFIXES:
#         if global_lines[reward]:
#             write_fasta(global_lines[reward], ROOT / f"all_sequences_wReward{reward}.fasta")

# if __name__ == "__main__":
#     main()


import os
import re
import json
from pathlib import Path
from typing import List, Dict, Optional

# === set your eval_protein root ===
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele3/parm_prollama_staSol_r4_r2_4_alpha8_ep1_bs32_pdbs2_p0.5_crossCluster/eval_protein")
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep1_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster/eval_protein")
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele4/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster/eval_protein")

#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts/parm_prollama_staSol_r4_r2_4_alpha8_ep3_bs32_pdbs2_p0.5_crossCluster/eval_protein")
#ROOT = Path("code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_multinode4x2A100/eval_protein")
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg/eval_protein")
#ROOT = Path("code/ckpts_sele/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep6_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_dataChoiceinCluster/eval_protein")
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_40.0/eval_protein")
#ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele2/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_5.0/eval_protein")
# ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele3/stparm_prollama_staSol_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_10.0/eval_protein")

ROOT = Path("/scratch/user/rujieyin/ST-PARM/code/ckpts_sele/stparm_prollama_staSolAff_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_reg_-1/eval_protein")

# reward levels to assemble separately (extend if you add more)
REWARD_SUFFIXES = ["1.0"]

# Regex helpers
# Support both:
#   aStab0.5_aSol0.5
#   aStab0.5_aSol0.3_aAff0.2
WEIGHT_DIR_RE = re.compile(
    r"aStab(?P<stab>[0-9.]+)_aSol(?P<sol>[0-9.]+)(?:_aAff(?P<aff>[0-9.]+))?$"
)

PROMPT_SEQ_RE = re.compile(r"Seq=<([^>]*)")   # capture after 'Seq=<' up to '>'
RESP_SEQ_RE   = re.compile(r"([^>]*)")        # capture everything before first '>'

def load_json_either(path: Path) -> List[Dict]:
    with path.open("r") as f:
        data = f.read().strip()
    try:
        obj = json.loads(data)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            # uncommon: dict wrapper
            return obj.get("data", [])
        return []
    except json.JSONDecodeError:
        items = []
        for line in data.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return items

def extract_prompt_prefix(prompt: str) -> str:
    m = PROMPT_SEQ_RE.search(prompt or "")
    seq = m.group(1) if m else ""
    return normalize_seq(seq)

def extract_response_suffix(response: str) -> str:
    m = RESP_SEQ_RE.match(response or "")
    seq = m.group(1) if m else ""
    return normalize_seq(seq)

def normalize_seq(seq: str) -> str:
    # letters only, uppercased
    return "".join(ch for ch in (seq or "") if ch.isalpha()).upper()

def write_fasta(lines: List[str], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))

def assemble_from_json(json_path: Path, stab: str, sol: str, aff: Optional[str] = None) -> List[str]:
    lines = []
    entries = load_json_either(json_path)
    for i, e in enumerate(entries):
        uid = e.get("uid", i)
        prefix = extract_prompt_prefix(e.get("prompt", ""))
        suffix = extract_response_suffix(e.get("response", ""))
        if not prefix and not suffix:
            continue
        full_seq = prefix + suffix
        # Header includes stab/sol; add aff if present
        header = f">{uid}_{stab}stab_{sol}sol"
        if aff is not None:
            header += f"_{aff}aff"
        lines += [header, full_seq]
    return lines

def main():
    if not ROOT.exists():
        raise SystemExit(f"Root not found: {ROOT}")

    # global collectors per reward
    global_lines = {r: [] for r in REWARD_SUFFIXES}

    # iterate weight dirs
    for weight_dir in sorted(
        [p for p in ROOT.iterdir() if p.is_dir() and WEIGHT_DIR_RE.search(p.name)]
    ):
        m = WEIGHT_DIR_RE.search(weight_dir.name)
        stab = m.group("stab")
        sol  = m.group("sol")
        aff  = m.group("aff")  # may be None for 2-label dirs

        # search under results subdirs (e.g., results/PROLLAMA_*/generation_wRewardX.json)
        results_root = weight_dir / "results"
        results_dirs = list(results_root.rglob("*")) if results_root.exists() else []
        # include the results root itself
        if results_root.exists():
            results_dirs.append(results_root)

        for reward in REWARD_SUFFIXES:
            # find files exactly matching the reward level
            matched = []
            for d in results_dirs:
                if d.is_dir():
                    cand = d / f"generation_wReward{reward}.json"
                    if cand.exists():
                        matched.append(cand)

            # collect and write per-weight fasta
            per_weight_lines: List[str] = []
            for jp in sorted(matched):
                per_weight_lines.extend(assemble_from_json(jp, stab, sol, aff))

            if per_weight_lines:
                out_fasta = results_root / f"sequences_wReward{reward}.fasta"
                write_fasta(per_weight_lines, out_fasta)
                # append to global
                global_lines[reward].extend(per_weight_lines)

    # write global per-reward FASTAs at root
    for reward in REWARD_SUFFIXES:
        if global_lines[reward]:
            write_fasta(global_lines[reward], ROOT / f"all_sequences_wReward{reward}.fasta")

if __name__ == "__main__":
    main()
