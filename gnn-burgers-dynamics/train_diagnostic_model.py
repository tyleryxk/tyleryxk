"""V4: Data-only GNN for unknown 2-D dynamics (64x64 dataset from V2).
Source of truth: observed trajectories. Burgers RHS is NEVER used by the model.
The warm-up derivative labels are finite differences of observed snapshots.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

# ===================== SETTINGS: FULL 64 x 64 EXPERIMENT =====================
SEED = 20261124
HIDDEN = 32
MESSAGE_PASSING_LAYERS = 2
PRETRAIN_EPOCHS = 80
PRETRAIN_UPDATES_PER_EPOCH = 25
PRETRAIN_BATCH_SIZE = 4
PRETRAIN_LR = 7e-4
ROLLOUT_EPOCHS = 35
ROLLOUT_UPDATES_PER_EPOCH = 10
ROLLOUT_STEPS = 4                 # 4 observation steps (0.2 time units)
RK4_SUBSTEPS = 5                  # 0.05 / 5 = 0.01
ROLLOUT_LR = 2e-4
VALIDATE_EVERY = 2
EARLY_STOP_CHECKS = 8
USE_GRADIENT_CHECKPOINT = True
CPU_THREADS = 4

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "results" / "reference_data" / "data.npz"
OUT = ROOT / "results" / "diagnostic_model"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(CPU_THREADS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 70, flush=True)
print("V4: FULL DATA-ONLY GNN EXPERIMENT", flush=True)
print("Device:", DEVICE, flush=True)
print("Reference data:", DATA_PATH, flush=True)
print("Output folder:", OUT, flush=True)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
else:
    print("WARNING: no CUDA GPU detected. This full run may take hours on CPU.", flush=True)
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Missing dataset: {DATA_PATH}")

with np.load(DATA_PATH, allow_pickle=False) as dat:
    train_np = dat["train"].astype(np.float32, copy=True)
    val_np = dat["val"].astype(np.float32, copy=True)
    test_np = dat["test"].astype(np.float32, copy=True)
    times = dat["times"].astype(np.float64, copy=True)

for label, arr in [("train",train_np), ("val",val_np), ("test",test_np)]:
    if arr.ndim != 5 or arr.shape[2] != 2 or arr.shape[3] != arr.shape[4]:
        raise ValueError(f"Bad {label} shape: {arr.shape}; expected [trajectories, time, 2, N, N]")
    if not np.isfinite(arr).all():
        raise ValueError(f"Nonfinite values in {label}")
if train_np.shape != (24,21,2,64,64) or val_np.shape != (4,21,2,64,64) or test_np.shape != (4,21,2,64,64):
    raise ValueError("Unexpected dataset shapes. This code expects the exact verified V2 dataset.")
if times.shape != (21,) or not np.allclose(np.diff(times), .05, rtol=0, atol=1e-9):
    raise ValueError(f"Expected 21 times at dt=0.05, got {times}")
OBS_DT = float(times[1]-times[0]); N = train_np.shape[-1]
if ROLLOUT_STEPS >= len(times): raise ValueError("Rollout longer than trajectory")

hashobj = hashlib.sha256()
with DATA_PATH.open("rb") as file:
    for chunk in iter(lambda: file.read(1024*1024), b""):
        hashobj.update(chunk)
DATA_SHA256 = hashobj.hexdigest()
print("Shapes:", train_np.shape, val_np.shape, test_np.shape, flush=True)
print("Dataset SHA256:", DATA_SHA256, flush=True)

# Scale is estimated on the TRAIN split only.
SCALE = np.sqrt(np.mean(train_np.astype(np.float64)**2, axis=(0,1,3,4))).astype(np.float32)
if (SCALE < 1e-5).any(): raise ValueError(f"Invalid velocity scale: {SCALE}")
print("Training-only channel RMS scale:", SCALE.tolist(), flush=True)

def tensorize(arr):
    x = arr / SCALE[None,None,:,None,None]
    return torch.from_numpy(x.copy()).to(DEVICE)

train = tensorize(train_np)
val = tensorize(val_np)
test = tensorize(test_np)
scale_t = torch.as_tensor(SCALE, device=DEVICE).view(1,1,2,1,1)

# 2nd-order finite differences of OBSERVED DATA (not the Burgers RHS).
def observed_derivative(y, dt):
    z = torch.empty_like(y)
    z[:,1:-1] = (y[:,2:] - y[:,:-2]) / (2*dt)
    z[:,0] = (-3*y[:,0] + 4*y[:,1] - y[:,2]) / (2*dt)
    z[:,-1] = (3*y[:,-1] - 4*y[:,-2] + y[:,-3]) / (2*dt)
    return z

train_d = observed_derivative(train, OBS_DT)
val_d = observed_derivative(val, OBS_DT)

class MessageBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.message = nn.Sequential(
            nn.Conv2d(2*width + 2, width, 1), nn.Tanh(),
            nn.Conv2d(width, width, 1), nn.Tanh(),
        )
        self.update = nn.Sequential(
            nn.Conv2d(2*width, width, 1), nn.Tanh(),
            nn.Conv2d(width, width, 1), nn.Tanh(),
        )
        directions = torch.tensor([(1,0),(-1,0),(0,1),(0,-1)], dtype=torch.float32)
        self.register_buffer("edge", directions.view(1,4,2,1,1))
        self.directions = ((1,0),(-1,0),(0,1),(0,-1))

    def forward(self, h):
        b,c,n,m = h.shape
        nei = torch.stack([
            torch.roll(h, shifts=(-di,-dj), dims=(-2,-1))
            for di,dj in self.directions
        ], dim=1)    # [B,4,C,N,N] -- 4 periodic graph edges per node
        self_state = h.unsqueeze(1).expand(-1,4,-1,-1,-1)
        offsets = self.edge.expand(b,-1,-1,n,m)
        inp = torch.cat((self_state, nei-self_state, offsets),dim=2)
        messages = self.message(inp.reshape(b*4,2*c+2,n,m))
        mean_msg = messages.reshape(b,4,c,n,m).mean(dim=1)
        return h + 0.5*self.update(torch.cat((h,mean_msg),dim=1))

class DynamicsGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2,HIDDEN,1),nn.Tanh())
        self.blocks = nn.ModuleList([MessageBlock(HIDDEN) for _ in range(MESSAGE_PASSING_LAYERS)])
        self.decoder = nn.Conv2d(HIDDEN,2,1)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.decoder.bias)

    def forward(self,x):
        h=self.encoder(x)
        for block in self.blocks:
            h=block(h)
        return self.decoder(h)

model = DynamicsGNN().to(DEVICE)
params=sum(p.numel() for p in model.parameters())
print("GNN parameter count:",params,flush=True)
if any("burgers" in k.lower() or "viscosity" in k.lower() for k in model.state_dict()):
    raise RuntimeError("Unexpected physical coefficient detected")


def integration_step(x,h,method):
    if method == "euler":
        return x + h*model(x)
    if method == "rk2":
        k1=model(x); k2=model(x + 0.5*h*k1)
        return x+h*k2
    if method == "rk4":
        k1=model(x); k2=model(x+0.5*h*k1)
        k3=model(x+0.5*h*k2); k4=model(x+h*k3)
        return x+(h/6.0)*(k1+2*k2+2*k3+k4)
    raise ValueError(method)


def advance(x,method="rk4",substeps=RK4_SUBSTEPS,save_memory=False):
    dt=OBS_DT/substeps
    for _ in range(substeps):
        if save_memory and torch.is_grad_enabled() and USE_GRADIENT_CHECKPOINT:
            x=checkpoint(lambda state: integration_step(state,dt,method), x, use_reentrant=False)
        else:
            x=integration_step(x,dt,method)
    return x


def autoregressive(start,nsteps,method="rk4",substeps=RK4_SUBSTEPS,save_memory=False):
    state=start
    result=[]
    for _ in range(nsteps):
        state=advance(state,method=method,substeps=substeps,save_memory=save_memory)
        result.append(state)
    return torch.stack(result,dim=1)


def ensure_finite(t,label):
    if not torch.isfinite(t).all():
        raise FloatingPointError(f"Nonfinite {label}; stop rather than saving broken results")


def write_history(path,rows):
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

# ===================== PHASE 1: OBSERVATION-DERIVATIVE WARMUP =====================
print("\nPHASE 1: pretrain on derivatives estimated from observations",flush=True)
opt=torch.optim.AdamW(model.parameters(),lr=PRETRAIN_LR,weight_decay=1e-6)
train_count,num_obs=train.shape[:2]
val_count=val.shape[0]
best_derivative_val=math.inf
pretrain_log=[]
start_clock=time.time()
pretrain_ckpt=OUT/"best_pretrain.pt"
for epoch in range(1,PRETRAIN_EPOCHS+1):
    model.train()
    losses=[]
    for _ in range(PRETRAIN_UPDATES_PER_EPOCH):
        idx_tr=torch.randint(0,train_count,(PRETRAIN_BATCH_SIZE,),device=DEVICE)
        idx_t=torch.randint(0,num_obs,(PRETRAIN_BATCH_SIZE,),device=DEVICE)
        x=train[idx_tr,idx_t]
        goal=train_d[idx_tr,idx_t]
        opt.zero_grad(set_to_none=True)
        pred=model(x)
        loss=(pred-goal).square().mean()
        ensure_finite(loss,"pretrain loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        vals=[]
        for i in range(val_count):
            pred=model(val[i]); target=val_d[i]
            vals.append(float((pred-target).square().mean()))
    score=float(np.mean(vals))
    if score < best_derivative_val:
        best_derivative_val=score
        torch.save(model.state_dict(),pretrain_ckpt)
    row={"phase":"derivative","epoch":epoch,"train_mse":float(np.mean(losses)),"val_mse":score}
    pretrain_log.append(row)
    if epoch==1 or epoch%5==0 or epoch==PRETRAIN_EPOCHS:
        print(f"PRETRAIN {epoch:03d}/{PRETRAIN_EPOCHS}  train={row['train_mse']:.6g} "
              f"val={score:.6g} best={best_derivative_val:.6g} elapsed={(time.time()-start_clock)/60:.1f}min",flush=True)
    write_history(OUT/"pretrain_history.csv",pretrain_log)
model.load_state_dict(torch.load(pretrain_ckpt,map_location=DEVICE,weights_only=True))
print("Warmup complete; restored best derivative-validation checkpoint",flush=True)

# ===================== PHASE 2: AUTOREGRESSIVE RK4 FINE TUNE =====================
print("\nPHASE 2: full-size 4-step autoregressive RK4 training",flush=True)
opt=torch.optim.AdamW(model.parameters(),lr=ROLLOUT_LR,weight_decay=1e-6)
windows_start=torch.tensor([0,5,10,16],device=DEVICE,dtype=torch.long)
if windows_start.max()+ROLLOUT_STEPS >= num_obs:
    raise ValueError("Validation window too long")

@torch.no_grad()
def val_rollout_mse():
    model.eval()
    losses=[]
    for i in range(val_count):
        for t in windows_start.tolist():
            pred=autoregressive(val[i:i+1,t],ROLLOUT_STEPS)
            target=val[i:i+1,t+1:t+ROLLOUT_STEPS+1]
            ensure_finite(pred,"validation rollout")
            losses.append(float((pred-target).square().mean()))
    return float(np.mean(losses))

best_rollout_val=val_rollout_mse()
rollout_ckpt=OUT/"best_rollout.pt"
torch.save(model.state_dict(),rollout_ckpt)
print(f"Before fine-tuning: validation 4-step MSE={best_rollout_val:.8g}",flush=True)
rollout_log=[{"epoch":0,"train_mse":float("nan"),"val_mse":best_rollout_val}]
no_improvements=0
for epoch in range(1,ROLLOUT_EPOCHS+1):
    model.train()
    losses=[]
    for _ in range(ROLLOUT_UPDATES_PER_EPOCH):
        i=int(torch.randint(train_count,(1,),device="cpu"))
        t=int(torch.randint(num_obs-ROLLOUT_STEPS,(1,),device="cpu"))
        start=train[i:i+1,t]
        goal=train[i:i+1,t+1:t+ROLLOUT_STEPS+1]
        opt.zero_grad(set_to_none=True)
        pred=autoregressive(start,ROLLOUT_STEPS,save_memory=True)
        loss=(pred-goal).square().mean()
        ensure_finite(loss,"rollout training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        losses.append(float(loss.detach()))
    avg=float(np.mean(losses))
    if epoch%VALIDATE_EVERY==0 or epoch==ROLLOUT_EPOCHS:
        score=val_rollout_mse()
        if score < best_rollout_val:
            best_rollout_val=score
            torch.save(model.state_dict(),rollout_ckpt)
            no_improvements=0
        else:
            no_improvements+=1
        rollout_log.append({"epoch":epoch,"train_mse":avg,"val_mse":score})
        print(f"ROLLOUT {epoch:03d}/{ROLLOUT_EPOCHS} train={avg:.6g} val={score:.6g} "
              f"best={best_rollout_val:.6g} elapsed={(time.time()-start_clock)/60:.1f}min",flush=True)
        write_history(OUT/"rollout_history.csv",rollout_log)
        if no_improvements>=EARLY_STOP_CHECKS:
            print("Validation early stopping",flush=True)
            break
    elif epoch%5==0:
        print(f"ROLLOUT {epoch:03d}/{ROLLOUT_EPOCHS} train={avg:.6g} "
              f"elapsed={(time.time()-start_clock)/60:.1f}min",flush=True)

# No more training. Test split is evaluated only after checkpoint selection.
model.load_state_dict(torch.load(rollout_ckpt,map_location=DEVICE,weights_only=True))
model.eval()
print("\nPHASE 3: held-out development-test evaluation, no training",flush=True)

@torch.no_grad()
def evaluate_method(method,substeps):
    outputs=[]
    for k in range(test.shape[0]):
        start=test[k:k+1,0]
        traj=autoregressive(start,num_obs-1,method=method,substeps=substeps)
        traj=torch.cat([start.unsqueeze(1),traj],dim=1)
        ensure_finite(traj,f"test rollout method={method} substeps={substeps}")
        outputs.append(traj)
    return torch.cat(outputs,dim=0)


def summaries(pred):
    physical_pred=pred*scale_t
    physical_ref=test*scale_t
    diff=physical_pred-physical_ref
    mse_time=diff.square().mean(dim=(2,3,4))
    per_frame_rel=diff.flatten(2).norm(dim=2)/physical_ref.flatten(2).norm(dim=2).clamp_min(1e-10)
    return {"final_relative_l2_mean_pct":100*float(per_frame_rel[:,-1].mean()),
            "final_relative_l2_per_trajectory_pct":(100*per_frame_rel[:,-1]).cpu().tolist(),
            "final_mse_mean":float(mse_time[:,-1].mean()),
            "all_times_mse_mean":float(mse_time[:,1:].mean()),
            "mean_relative_l2_time_pct":(100*per_frame_rel.mean(dim=0)).cpu().tolist()},physical_pred

results={}
arrays={"times":times,"reference":test_np.copy()}
# At fixed learned vector field, these are integrator-sensitivity tests,
# NOT independently retrained integrator comparisons.
methods=[("rk4_sub5","rk4",5),("rk4_sub10","rk4",10),
         ("rk2_sub5","rk2",5),("euler_sub5","euler",5)]
for name,method,nsub in methods:
    try:
        y=evaluate_method(method,nsub)
        results[name],physical=summaries(y)
        arrays[name]=physical.cpu().numpy().astype(np.float32)
        print(f"{name:12s} final relative L2 = {results[name]['final_relative_l2_mean_pct']:.3f}% "
              f"final MSE={results[name]['final_mse_mean']:.6g}",flush=True)
    except FloatingPointError as err:
        results[name]={"status":"nonfinite/unstable","error":str(err)}
        print(f"{name:12s} UNSTABLE: {err}",flush=True)

persistence=test[:,0:1].expand_as(test)
results["persistence"],_=summaries(persistence)
print(f"persistence  final relative L2 = {results['persistence']['final_relative_l2_mean_pct']:.3f}%",flush=True)

np.savez_compressed(OUT/"test_predictions.npz",**arrays)
metadata={
    "research_question":"Learn unknown 2-D dynamics from observations; test numerical integrator sensitivity",
    "type":"fully data-driven GNN; no known Burgers PDE operators in training or architecture",
    "dataset_sha256":DATA_SHA256,
    "data_path":str(DATA_PATH),
    "data_shapes":{"train":list(train_np.shape),"val":list(val_np.shape),"test":list(test_np.shape)},
    "seed":SEED,"torch_version":torch.__version__,"device":str(DEVICE),
    "network_parameters":params,"hidden":HIDDEN,"message_passing_layers":MESSAGE_PASSING_LAYERS,
    "train_channel_scale":SCALE.tolist(),"observation_dt":OBS_DT,
    "pretrain_epochs":PRETRAIN_EPOCHS,"pretrain_updates_per_epoch":PRETRAIN_UPDATES_PER_EPOCH,
    "rollout_epochs_target":ROLLOUT_EPOCHS,"rollout_updates_per_epoch":ROLLOUT_UPDATES_PER_EPOCH,
    "rollout_steps":ROLLOUT_STEPS,"rk4_substeps_train":RK4_SUBSTEPS,
    "best_pretrain_validation_derivative_mse":best_derivative_val,
    "best_rollout_validation_mse":best_rollout_val,
    "test_results":results,
    "elapsed_minutes":(time.time()-start_clock)/60,
    "note":"Original V2/V3 test trajectories were previously inspected, so these are DEVELOPMENT test results. Generate new untouched test trajectories before final paper. RK2/Euler/RK4 are evaluated on identical RK4-trained model, not independently trained integrators."
}
with (OUT/"metrics.json").open("w",encoding="utf-8") as f:
    json.dump(metadata,f,indent=2,ensure_ascii=False)
fig,ax=plt.subplots(figsize=(8,5))
for name in ("rk4_sub5","rk4_sub10","rk2_sub5","euler_sub5","persistence"):
    if "mean_relative_l2_time_pct" in results[name]:
        ax.plot(times,results[name]["mean_relative_l2_time_pct"],label=name)
ax.set(xlabel="Time",ylabel="Mean relative L2 error (%)",title="Held-out test: same GNN, different integrators")
ax.grid(alpha=0.3);ax.legend();fig.tight_layout()
fig.savefig(OUT/"rollout_errors.png",dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,5))
ax.plot([r["epoch"] for r in pretrain_log],[r["train_mse"] for r in pretrain_log],label="train")
ax.plot([r["epoch"] for r in pretrain_log],[r["val_mse"] for r in pretrain_log],label="validation")
ax.set(xlabel="Epoch",ylabel="Observed derivative MSE",title="GNN derivative warmup")
ax.set_yscale("log");ax.grid(alpha=.3);ax.legend();fig.tight_layout()
fig.savefig(OUT/"pretrain_curve.png",dpi=170);plt.close(fig)

print("\nCOMPLETE. Results:",OUT,flush=True)
print("Saved: best_pretrain.pt, best_rollout.pt, metrics.json, test_predictions.npz, plots, CSV logs",flush=True)
