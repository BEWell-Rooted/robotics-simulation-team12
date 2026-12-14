"""lerobot-train 을 그대로 돌리되, 학습 손실에 두 가지 변형 중 하나(또는 둘 다)를 더한다. 평가용 체크포인트는 원래 SmolVLA 와 같다.

  python tools/train_variants.py --dataset-root <merged> [--grasp-weight 3] [--foresight-coef 0.1] --max-vram-gb 7.5 -- <lerobot-train 인자>

--grasp-weight W   잡는 순간 가중 학습: 앞으로 50 step(행동 묶음) 안에 그리퍼가 닫히거나, 닫힌 지 10 step 이 안 된 표본의
                   손실을 W 배로 센다 (가중 평균이라 전체 손실 크기는 그대로). lerobot 의 표본 가중(RA-BC)과 같은 식이다.
--foresight-coef λ 잡을 자세 미리 맞히기: 행동 전문가의 출력(행동 토큰 50개 평균)에서 "이 시범에서 다음에 그리퍼가 닫힐 때의
                   팔 관절 14개 - 지금 팔 관절"을 맞히는 작은 머리를 붙이고, 그 오차(표준화한 MSE)를 λ 배로 더한다.
                   물체 위치가 무작위라 지금 팔 자세만으로는 답할 수 없고 영상을 봐야 한다. 머리는 정책 모듈에 등록하지 않아서
                   저장되는 model.safetensors 에 들어가지 않는다 (평가 로더·공식 평가는 그대로).

시범의 그리퍼 명령은 1=열림, 0=닫힘 (action 14=오른쪽, 15=왼쪽). 닫힘 = 0.5 아래로 내려가는 프레임.
"""
import argparse
import atexit
import glob
import json
import os
import sys

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset-root", required=True)
p.add_argument("--grasp-weight", type=float, default=1.0)
p.add_argument("--grasp-before", type=int, default=49, help="닫힘이 표본 프레임 뒤 몇 step 안에 있으면 가중 (행동 묶음 50 = 0..49)")
p.add_argument("--grasp-after", type=int, default=10, help="닫힘 뒤 몇 step 까지 가중")
p.add_argument("--foresight-coef", type=float, default=0.0)
p.add_argument("--foresight-hidden", type=int, default=256)
p.add_argument("--max-vram-gb", type=float, default=7.5)
a, rest = p.parse_known_args()
rest = rest[1:] if rest and rest[0] == "--" else rest

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

total = torch.cuda.get_device_properties(0).total_memory
fraction = min(1.0, a.max_vram_gb * 1024 ** 3 / total)
torch.cuda.set_per_process_memory_fraction(fraction, 0)
print(f"VRAM cap: {a.max_vram_gb} GB of {total / 1024 ** 3:.1f} GB (fraction {fraction:.3f})", flush=True)


@atexit.register
def report():
    print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB, "
          f"allocated {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB", flush=True)


# ---- 데이터셋 전체에서 프레임별 표 만들기 (index 열 = 행 번호) ----
files = sorted(glob.glob(os.path.join(a.dataset_root, "data", "*", "*.parquet")))
df = pd.concat([pd.read_parquet(f, columns=["action", "observation.state", "episode_index", "index"]) for f in files])
df = df.sort_values("index")
assert (df["index"].values == np.arange(len(df))).all(), "index 열이 0..N-1 이 아니다"
A = np.stack(df["action"].values).astype(np.float32)
S = np.stack(df["observation.state"].values).astype(np.float32)
EP = df["episode_index"].values
N = len(df)

close = np.zeros(N, dtype=bool)  # 이 프레임에서 그리퍼(둘 중 하나)가 닫힘으로 바뀜
for j in (14, 15):
    shut = A[:, j] < 0.5
    prev = np.r_[False, shut[:-1]]
    same_ep = np.r_[False, EP[1:] == EP[:-1]]
    close |= shut & ~prev & same_ep

near = np.zeros(N, dtype=bool)
next_close = np.full(N, -1, dtype=np.int64)
for e in np.unique(EP):
    idx = np.where(EP == e)[0]
    lo, hi = idx[0], idx[-1]
    cs = idx[close[idx]]
    for c in cs:
        near[max(lo, c - a.grasp_before): min(hi, c + a.grasp_after) + 1] = True
    nxt = -1
    for i in idx[::-1]:
        if close[i]:
            nxt = i
        next_close[i] = nxt

weight = np.where(near, a.grasp_weight, 1.0).astype(np.float32)
valid = next_close >= 0
delta = np.zeros((N, 14), dtype=np.float32)
delta[valid] = S[next_close[valid], :14] - S[valid, :14]
d_std = delta[valid].std(0) + 1e-3
target = delta / d_std
print(f"frames {N}, close events {int(close.sum())}, weighted frames {near.mean():.1%} (w={a.grasp_weight}), "
      f"foresight valid {valid.mean():.1%} (coef={a.foresight_coef})", flush=True)

W_T = torch.from_numpy(weight)
TGT_T = torch.from_numpy(target)
VALID_T = torch.from_numpy(valid)

# ---- SmolVLA 패치 ----
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

_orig_forward = SmolVLAPolicy.forward
_orig_optim = SmolVLAPolicy.get_optim_params
_state = {"logged": False, "head": None, "feat": None}


def _get_optim_params(self):
    params = list(_orig_optim(self))
    if a.foresight_coef > 0:
        H = self.model.vlm_with_expert.expert_hidden_size
        dev = next(self.parameters()).device
        head = nn.Sequential(nn.Linear(H, a.foresight_hidden), nn.GELU(), nn.Linear(a.foresight_hidden, 14)).to(dev)
        _state["head"] = head  # 정책 모듈에 등록하지 않음 → 저장되지 않음

        def hook(_m, inp, _out):
            if self.training:
                _state["feat"] = inp[0]  # (B, chunk, H) float32
        self.model.action_out_proj.register_forward_hook(hook)
        params += list(head.parameters())
        print(f"foresight head: {H}->{a.foresight_hidden}->14, {sum(q.numel() for q in head.parameters())} params", flush=True)
    return params


def _forward(self, batch, noise=None, time=None, reduction="mean"):
    if reduction != "mean" or not self.training:
        return _orig_forward(self, batch, noise=noise, time=time, reduction=reduction)
    idx = batch["index"].reshape(-1).long().cpu()
    if not _state["logged"]:
        print(f"batch keys: {sorted(batch.keys())}", flush=True)
        _state["logged"] = True
    per_sample, out = _orig_forward(self, batch, noise=noise, time=time, reduction="none")
    w = W_T[idx].to(per_sample.device)
    loss = (per_sample * w).sum() / w.sum()
    out["flow_loss_weighted"] = loss.item()
    if a.foresight_coef > 0 and _state["feat"] is not None:
        pred = _state["head"](_state["feat"].mean(dim=1))
        tgt = TGT_T[idx].to(pred.device)
        m = VALID_T[idx].to(pred.device).float()
        aux = (((pred - tgt) ** 2).mean(dim=1) * m).sum() / m.sum().clamp(min=1.0)
        loss = loss + a.foresight_coef * aux
        out["foresight_loss"] = aux.item()
        _state["feat"] = None
    out["loss"] = loss.item()
    run = _state.setdefault("run", {"n": 0, "flow": 0.0, "fs": 0.0, "fs_n": 0})
    run["n"] += 1
    run["flow"] += out["flow_loss_weighted"]
    if "foresight_loss" in out:
        run["fs"] += out["foresight_loss"]
        run["fs_n"] += 1
    if run["n"] == 500:
        fs = f" foresight {run['fs'] / run['fs_n']:.4f}" if run["fs_n"] else ""
        print(f"VARIANT last500 flow_weighted {run['flow'] / run['n']:.4f}{fs}", flush=True)
        _state["run"] = {"n": 0, "flow": 0.0, "fs": 0.0, "fs_n": 0}
    return loss, out


SmolVLAPolicy.forward = _forward
SmolVLAPolicy.get_optim_params = _get_optim_params

json.dump({"grasp_weight": a.grasp_weight, "grasp_before": a.grasp_before, "grasp_after": a.grasp_after,
           "foresight_coef": a.foresight_coef, "foresight_hidden": a.foresight_hidden,
           "weighted_frac": float(near.mean()), "foresight_valid_frac": float(valid.mean()),
           "delta_std": d_std.tolist(), "dataset_root": a.dataset_root, "lerobot_args": rest},
          open(os.environ.get("VARIANT_META", "/dev/null"), "w"), ensure_ascii=False, indent=1)

sys.argv = ["lerobot-train", *rest]
from lerobot.scripts.lerobot_train import main  # noqa: E402

main()
