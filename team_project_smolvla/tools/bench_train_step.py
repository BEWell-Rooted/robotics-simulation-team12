"""합성 배치로 SmolVLA 학습 step 시간을 잰다 (머신 간 학습 속도 비교용, 성능 수치가 아니다).

  HF_HUB_OFFLINE=1 python bench_train_step.py --steps 60 --warmup 10

베이스라인과 같은 조건: lerobot/smolvla_base, batch 16, fp32, action expert 만 학습, AdamW(lr 1e-4, betas 0.9/0.95),
grad clip 10, PyTorch 메모리 상한 7.0GB. 입력은 우리 데이터와 같은 모양의 난수다
(front 480x640, 손목 640x480 두 장, state 16, action 50x16, T1~T10 지시문).
데이터 로딩(영상 디코딩)은 포함하지 않는다 — 학습 로그의 updt_s 에 해당하는 값만 잰다.
"""
import argparse
import json
import os
import platform
import subprocess
import time

import torch

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--steps", type=int, default=60)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max-vram-gb", type=float, default=7.0)
p.add_argument("--out", help="결과 JSON 경로")
a = p.parse_args()

total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 1024 ** 3 / total), 0)
torch.manual_seed(1000)

from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

INSTRUCTIONS = [
    "put the black bowl on the plate.",
    "Pick the akita black bowl on the cookies box and place it on the plate.",
    "Pick up the ketchup, and put it in the basket.",
    "Open the top drawer of the cabinet.",
    "Open the microwave.",
    "Turn on the stove.",
    "Open the top layer of the drawer and put the bowl inside.",
    "Stack the black bowl in the middle on the black bowl at the back.",
    "Put the black bowl in the bottom drawer of the cabinet and close it.",
    "Pick up the alphabet soup and the tomato sauce, and put them in the basket.",
]

t0 = time.monotonic()
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
policy.to("cuda").train()
load_s = time.monotonic() - t0
tok = AutoTokenizer.from_pretrained(policy.config.vlm_model_name)
B = a.batch
text = [INSTRUCTIONS[i % len(INSTRUCTIONS)] + "\n" for i in range(B)]
enc = tok(text, padding="longest", max_length=policy.config.tokenizer_max_length, truncation=True, return_tensors="pt")
dev = "cuda"
batch = {
    "observation.images.camera1": torch.rand(B, 3, 480, 640, device=dev),
    "observation.images.camera2": torch.rand(B, 3, 640, 480, device=dev),
    "observation.images.camera3": torch.rand(B, 3, 640, 480, device=dev),
    "observation.state": torch.randn(B, 16, device=dev),
    "action": torch.randn(B, policy.config.chunk_size, 16, device=dev),
    "action_is_pad": torch.zeros(B, policy.config.chunk_size, dtype=torch.bool, device=dev),
    "observation.language.tokens": enc["input_ids"].to(dev),
    "observation.language.attention_mask": enc["attention_mask"].bool().to(dev),
}
learnable = sum(x.numel() for x in policy.parameters() if x.requires_grad)
n_total = sum(x.numel() for x in policy.parameters())
opt = torch.optim.AdamW([x for x in policy.parameters() if x.requires_grad], lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

times, losses = [], []
for step in range(a.warmup + a.steps):
    torch.cuda.synchronize()
    t = time.monotonic()
    loss, _ = policy.forward(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    opt.step()
    opt.zero_grad()
    torch.cuda.synchronize()
    times.append(time.monotonic() - t)
    losses.append(float(loss))
    if step % 10 == 0:
        print(f"step {step:3d} {times[-1]:.3f} s loss {losses[-1]:.4f}", flush=True)

m = torch.tensor(times[a.warmup:])
smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True).stdout
own = [int(l.split(",")[1]) for l in smi.strip().splitlines() if l.split(",")[0].strip() == str(os.getpid())]
res = {
    "host": platform.node(), "machine": platform.machine(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    "batch": B, "steps_measured": a.steps, "warmup": a.warmup, "language_tokens": int(enc["input_ids"].shape[1]),
    "learnable_params": learnable, "total_params": n_total, "policy_load_s": round(load_s, 1),
    "step_s_mean": round(float(m.mean()), 4), "step_s_median": round(float(m.median()), 4),
    "step_s_min": round(float(m.min()), 4), "step_s_max": round(float(m.max()), 4),
    "hours_for_25000_steps_update_only": round(float(m.mean()) * 25000 / 3600, 2),
    "torch_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2),
    "torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
    "nvidia_smi_process_mib": own[0] if own else None,
    "loss_first_last": [round(losses[0], 4), round(losses[-1], 4)],
}
print("BENCH", json.dumps(res), flush=True)
if a.out:
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
