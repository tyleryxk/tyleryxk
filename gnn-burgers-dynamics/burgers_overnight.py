"""Overnight reproducible experiment for unknown-dynamics GNN (no PDE in model).

Usage: python -u burgers_overnight.py
Dependencies: numpy, torch, matplotlib (existing V4 environment).

Input: results/research_v2/data.npz, optionally results/research_v4/best_rollout.pt.
Output: results/research_overnight/*, including auto-generated REPORT.md.

IMPORTANT: simulator RHS is used ONLY to generate NEW, untouched final test data.
Model and training consume observed states only, never simulator gradients or RHS.
"""
from __future__ import annotations
import csv
import json
import math
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -------- User-changeable runtime budget / experiment configuration --------
SEEDS = (20261124, 20261125)
TRAIN_COUNTS = (6, 12, 24)
METHODS = ('euler', 'rk2', 'rk4')
WARMUP_EPOCHS = 65
WARMUP_UPDATES = 22
FINE_EPOCHS = 16
FINE_UPDATES = 10
FINE_LR = 6e-5                  # intentionally conservative after V4 divergence
WARMUP_LR = 7e-4
BATCH = 4
HIDDEN = 32
BLOCKS = 2
RK4_DIAGNOSTIC_SUBSTEPS = (5, 10, 20, 40)
TRAIN_SUBSTEPS = 10           # fixed for all methods; test with 20/40 separately
MAX_HOURS = 10.0              # safeguard: finish with available results if exceeded
CPU_THREADS = 4
FINAL_TEST_TRAJECTORIES = 8
FINAL_SEED = 20261231        # untouched independent trajectories, same IC distribution
FINAL_EVALUATION_SUBSTEPS = 20
RUN_FINAL_OOD = True

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'/'research_v2'/'data.npz'
V4_CHECKPOINT = ROOT/'results'/'research_v4'/'best_rollout.pt'
if not V4_CHECKPOINT.is_file():
    V4_CHECKPOINT = ROOT/'checkpoints'/'v4_diagnostic.pt'
OUT = ROOT/'results'/'research_overnight'
OUT.mkdir(parents=True, exist_ok=True)
CKPTS = OUT/'checkpoints'; CKPTS.mkdir(exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(CPU_THREADS)
CLOCK = time.monotonic()

def elapsed(): return (time.monotonic()-CLOCK)/3600

def log(*args): print('[overnight %5.2fh]' % elapsed(), *args, flush=True)

def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)

def json_read(path,default):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default

STATE_FILE=OUT/'progress.json'
state=json_read(STATE_FILE,{'completed':{},'failures':{},'config':{}})

def save(): atomic_json(STATE_FILE,state)

def key(seed,count,method):return f's{seed}_n{count}_{method}'

if not DATA.is_file():raise FileNotFoundError(f'Expected existing V2 dataset: {DATA}')
with np.load(DATA,allow_pickle=False) as f:
    train_np=f['train'].astype(np.float32).copy()
    val_np=f['val'].astype(np.float32).copy()
    old_test_np=f['test'].astype(np.float32).copy()
    times=f['times'].astype(np.float64).copy()
assert train_np.shape == (24,21,2,64,64)
assert val_np.shape == (4,21,2,64,64)
assert old_test_np.shape == (4,21,2,64,64)
assert np.allclose(np.diff(times),0.05,atol=1e-9)
N=64; DT=float(times[1]-times[0]); OBS=21
scale=np.sqrt(np.mean(train_np.astype(np.float64)**2,axis=(0,1,3,4))).astype(np.float32)
assert np.all(scale>1e-6)
scale_t=torch.tensor(scale,device=DEVICE).view(1,1,2,1,1)

def as_tensor(a):
    return torch.from_numpy((a / scale[None,None,:,None,None]).copy()).to(DEVICE)
train=as_tensor(train_np); val=as_tensor(val_np); old_test=as_tensor(old_test_np)

def observed_derivative(x):
    d=torch.empty_like(x)
    d[:,1:-1]=(x[:,2:]-x[:,:-2])/(2*DT)
    d[:,0]=(-3*x[:,0]+4*x[:,1]-x[:,2])/(2*DT)
    d[:,-1]=(3*x[:,-1]-4*x[:,-2]+x[:,-3])/(2*DT)
    return d
train_d=observed_derivative(train); val_d=observed_derivative(val)

class MessageBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message=nn.Sequential(nn.Conv2d(width*2+2,width,1),nn.Tanh(),
                                   nn.Conv2d(width,width,1),nn.Tanh())
        self.update=nn.Sequential(nn.Conv2d(width*2,width,1),nn.Tanh(),
                                  nn.Conv2d(width,width,1),nn.Tanh())
        direction=torch.tensor([(1,0),(-1,0),(0,1),(0,-1)],dtype=torch.float32)
        self.register_buffer('edge',direction.view(1,4,2,1,1))
        self.directions=((1,0),(-1,0),(0,1),(0,-1))
    def forward(self,h):
        b,c,n,m=h.shape
        nei=torch.stack([torch.roll(h,(-di,-dj),dims=(-2,-1))
                         for di,dj in self.directions],dim=1)
        center=h.unsqueeze(1).expand(-1,4,-1,-1,-1)
        offsets=self.edge.expand(b,-1,-1,n,m)
        messages=self.message(torch.cat((center,nei-center,offsets),dim=2).reshape(b*4,2*c+2,n,m))
        mean_msg=messages.reshape(b,4,c,n,m).mean(dim=1)
        return h+0.5*self.update(torch.cat((h,mean_msg),dim=1))

class DynamicsGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(2,HIDDEN,1),nn.Tanh())
        self.blocks=nn.ModuleList([MessageBlock(HIDDEN) for _ in range(BLOCKS)])
        self.decoder=nn.Conv2d(HIDDEN,2,1)
        nn.init.normal_(self.decoder.weight,0,0.01)
        nn.init.zeros_(self.decoder.bias)
    def forward(self,x):
        h=self.encoder(x)
        for block in self.blocks: h=block(h)
        return self.decoder(h)

def finite(x):return bool(torch.isfinite(x).all())

def step(model,x,h,method):
    if method=='euler':return x+h*model(x)
    if method=='rk2':
        k1=model(x)
        return x+h*model(x+0.5*h*k1)
    if method=='rk4':
        k1=model(x);k2=model(x+0.5*h*k1)
        k3=model(x+0.5*h*k2);k4=model(x+h*k3)
        return x+(h/6)*(k1+2*k2+2*k3+k4)
    raise ValueError(method)

def advance(model,x,method,substeps,grad_checkpoint=False):
    h=DT/substeps
    for _ in range(substeps):
        if grad_checkpoint and torch.is_grad_enabled():
            x=checkpoint(lambda z:step(model,z,h,method),x,use_reentrant=False)
        else:x=step(model,x,h,method)
    return x

def rollout(model,x,steps,method,substeps,grad_checkpoint=False):
    seq=[]
    for _ in range(steps):
        x=advance(model,x,method,substeps,grad_checkpoint)
        seq.append(x)
    return torch.stack(seq,dim=1)

@torch.no_grad()
def score_windows(model,method,substeps):
    model.eval(); vals=[]
    for i in range(len(val)):
        for t in (0,5,10,16):
            y=rollout(model,val[i:i+1,t],4,method,substeps)
            if not finite(y):return math.inf
            vals.append(float((y-val[i:i+1,t+1:t+5]).square().mean()))
    return float(np.mean(vals))

@torch.no_grad()
def evaluate(model,dataset,method,substeps):
    model.eval(); all_pred=[]
    for i in range(len(dataset)):
        start=dataset[i:i+1,0]
        pred=rollout(model,start,OBS-1,method,substeps)
        if not finite(pred):raise FloatingPointError('nonfinite numerical trajectory')
        all_pred.append(torch.cat((start.unsqueeze(1),pred),dim=1))
    pred=torch.cat(all_pred,dim=0)
    diff=(pred-dataset)*scale_t
    physical=dataset*scale_t
    mse=diff.square().mean(dim=(2,3,4))
    rel=(diff.flatten(2).norm(dim=2)/physical.flatten(2).norm(dim=2).clamp_min(1e-12))
    return {'final_relative_l2_pct':100*float(rel[:,-1].mean()),
            'mean_relative_l2_pct':100*float(rel[:,1:].mean()),
            'final_mse':float(mse[:,-1].mean()),
            'rel_time_pct':(100*rel.mean(dim=0)).cpu().tolist(),
            'per_trajectory_pct':(100*rel[:,-1]).cpu().tolist()},pred

# ----- Stage A: convergence study on existing V4 model (development set) -----
# Uses same model + old held-out trajectories. Not a final independent test.
def diagnostic():
    name='diagnostic_v4'
    if name in state['completed']:return
    if not V4_CHECKPOINT.exists():
        state['failures'][name]='V4 checkpoint missing: skipped';save();return
    log('A: V4 numerical convergence diagnostic')
    model=DynamicsGNN().to(DEVICE)
    model.load_state_dict(torch.load(V4_CHECKPOINT,map_location=DEVICE,weights_only=True))
    data={};preds={}
    for ns in RK4_DIAGNOSTIC_SUBSTEPS:
        try:
            metrics,pred=evaluate(model,old_test,'rk4',ns)
            data[str(ns)]=metrics;preds[ns]=pred
            log('  RK4 substeps',ns,'relative error %.3f%%'%metrics['final_relative_l2_pct'])
        except Exception as e:
            data[str(ns)]={'failure':str(e)}
            log('  RK4 substeps',ns,'failed:',e)
    diffs={}
    for a,b in zip(RK4_DIAGNOSTIC_SUBSTEPS[:-1],RK4_DIAGNOSTIC_SUBSTEPS[1:]):
        if a in preds and b in preds:
            d=(preds[a]-preds[b])*scale_t
            truth=old_test*scale_t
            diffs[f'{a}_vs_{b}']=100*float((d[:,-1].flatten(1).norm(dim=1) /
                                           truth[:,-1].flatten(1).norm(dim=1)).mean())
    data['inter_resolution_difference_pct']=diffs
    atomic_json(OUT/'diagnostic_v4.json',data)
    state['completed'][name]={'path':'diagnostic_v4.json'};save()

# ------ Stage B: derivative pretraining per (seed, train size), cached ------
def warmup(seed,count):
    path=CKPTS/f'warmup_s{seed}_n{count}.pt'
    if path.exists():return path
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=DynamicsGNN().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=WARMUP_LR,weight_decay=1e-6)
    best=math.inf
    train_idx=torch.randperm(24)[:count].tolist()    # consistent nested subsets under same seed
    for epoch in range(1,WARMUP_EPOCHS+1):
        model.train()
        for _ in range(WARMUP_UPDATES):
            loc=torch.randint(count,(BATCH,),device=DEVICE)
            ti=torch.randint(OBS,(BATCH,),device=DEVICE)
            idx=torch.tensor([train_idx[int(v)] for v in loc.cpu().tolist()],device=DEVICE)
            pred=model(train[idx,ti]); target=train_d[idx,ti]
            loss=(pred-target).square().mean()
            if not finite(loss):raise FloatingPointError('nonfinite warmup loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        model.eval()
        with torch.no_grad():
            vl=np.mean([float((model(val[i])-val_d[i]).square().mean()) for i in range(len(val))])
        if vl<best:
            best=float(vl)
            torch.save({'model':model.state_dict(),'train_indices':train_idx,'best_derivative_val_mse':best,
                        'epoch':epoch},path)
        if epoch==1 or epoch%15==0 or epoch==WARMUP_EPOCHS:
            log('  warmup',seed,count,'epoch',epoch,'val derivative MSE=%.6g'%vl,'best=%.6g'%best)
    return path

# ------ Stage C: fair training arms; same architecture and warmup per seed/count ------
def train_arm(seed,count,method):
    name=key(seed,count,method)
    if name in state['completed']:return
    if elapsed()>MAX_HOURS:
        log('Time budget reached. Remaining arms skipped; report will use completed results.')
        return
    log('TRAIN ARM',name,'substeps',TRAIN_SUBSTEPS)
    path=warmup(seed,count)
    ck=torch.load(path,map_location=DEVICE,weights_only=True)
    model=DynamicsGNN().to(DEVICE);model.load_state_dict(ck['model'])
    idxs=ck['train_indices']
    before=score_windows(model,method,TRAIN_SUBSTEPS)
    if not math.isfinite(before):
        raise FloatingPointError('Warmup cannot integrate stably with '+method)
    best=before;best_epoch=0
    final_path=CKPTS/(name+'.pt')
    torch.save(model.state_dict(),final_path)
    opt=torch.optim.AdamW(model.parameters(),lr=FINE_LR,weight_decay=1e-6)
    no_improve=0
    history=[]
    for ep in range(1,FINE_EPOCHS+1):
        model.train();losses=[]
        for _ in range(FINE_UPDATES):
            idx=idxs[int(torch.randint(len(idxs),(1,)))]
            t=int(torch.randint(OBS-4,(1,)))
            pred=rollout(model,train[idx:idx+1,t],4,method,TRAIN_SUBSTEPS,grad_checkpoint=True)
            loss=(pred-train[idx:idx+1,t+1:t+5]).square().mean()
            if not finite(loss):raise FloatingPointError('nonfinite rollout loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),0.5)
            opt.step();losses.append(float(loss.detach()))
        if ep%2==0 or ep==FINE_EPOCHS:
            score=score_windows(model,method,TRAIN_SUBSTEPS)
            history.append({'epoch':ep,'train_mse':float(np.mean(losses)),'val_mse':score})
            if math.isfinite(score) and score<best:
                best=score;best_epoch=ep;no_improve=0
                torch.save(model.state_dict(),final_path)
            else:no_improve+=1
            log('  ',name,'epoch',ep,'val %.6g'%score,'best %.6g'%best)
            if no_improve>=5:break
    model.load_state_dict(torch.load(final_path,map_location=DEVICE,weights_only=True))
    # Development testing ONLY. Old test has been seen in prior experimental work.
    dev={}
    for sub in (10,20):
        try:dev[f'{method}_{sub}']=evaluate(model,old_test,method,sub)[0]
        except Exception as e:dev[f'{method}_{sub}']={'failure':str(e)}
    result={'seed':seed,'count':count,'method':method,'best_epoch':best_epoch,
            'best_val_rollout_mse':best,'initial_val_rollout_mse':before,
            'warmup_val_derivative_mse':ck['best_derivative_val_mse'],
            'train_indices':idxs,'dev':dev,'history':history,
            'checkpoint':final_path.name}
    atomic_json(OUT/(name+'.json'),result)
    state['completed'][name]={'result':name+'.json','checkpoint':final_path.name}
    save()

# --- Final reference-only simulator. Called once after all model decisions. ---
# This is not imported or called by neural network training.
def generate_final_reference():
    final_path=OUT/'untouched_final_data.npz'
    if final_path.exists():
        with np.load(final_path,allow_pickle=False) as f:
            return f['iid'].astype(np.float32),f['ood'].astype(np.float32)
    log('Generating NEW final reference trajectories (simulator used ONLY HERE)')
    nu=0.15;h=2*np.pi/N
    axis=np.arange(N,dtype=np.float64)*h
    X,Y=np.meshgrid(axis,axis,indexing='ij')
    def upwind(a,v,axis):
        dl=(a-np.roll(a,1,axis=axis))/h
        dr=(np.roll(a,-1,axis=axis)-a)/h
        return np.where(v>=0,dl,dr)
    def lap(a):
        return (np.roll(a,1,0)+np.roll(a,-1,0)+
                np.roll(a,-1,1)+np.roll(a,1,1)-4*a)/h**2
    def rhs(u,v):
        return (-u*upwind(u,u,0)-v*upwind(u,v,1)+nu*lap(u),
                -u*upwind(v,u,0)-v*upwind(v,v,1)+nu*lap(v))
    def rk(u,v,dt):
        a,b=rhs(u,v);c,d=rhs(u+dt*a/2,v+dt*b/2)
        e,f=rhs(u+dt*c/2,v+dt*d/2);g,j=rhs(u+dt*e,v+dt*f)
        return u+dt*(a+2*c+2*e+g)/6,v+dt*(b+2*d+2*f+j)/6
    def sample(rng,ood=False):
        u=np.zeros((N,N),dtype=np.float64);v=u.copy()
        ks=(1,2,3) if ood else (1,2)
        amplitude=0.7 if ood else 0.5
        for k in ks:
            a,b,c,d=rng.uniform(-amplitude,amplitude,size=4)
            u+=a*np.sin(k*X)+b*np.cos(k*Y)
            v+=c*np.sin(k*Y)+d*np.cos(k*X)
        return u,v
    def run_batch(rng,ood):
        result=[]
        for z in range(FINAL_TEST_TRAJECTORIES):
            u,v=sample(rng,ood)
            seq=[np.stack((u,v))]
            for t in range(500):
                u,v=rk(u,v,0.002)
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    raise FloatingPointError('reference solver diverged')
                if (t+1)%25==0:seq.append(np.stack((u,v)))
            result.append(np.stack(seq).astype(np.float32))
            log('  final',('OOD' if ood else 'IID'),z+1,'/',FINAL_TEST_TRAJECTORIES)
        return np.stack(result)
    rng=np.random.default_rng(FINAL_SEED)
    iid=run_batch(rng,False)
    ood=run_batch(rng,True) if RUN_FINAL_OOD else np.empty((0,21,2,64,64),np.float32)
    np.savez_compressed(final_path,iid=iid,ood=ood,times=times,seed=FINAL_SEED)
    return iid,ood

# ------------------- Final evaluation & auto-report --------------------------
def make_report():
    log('Constructing report and plots from completed stages')
    records=[]
    for k,desc in state['completed'].items():
        if not isinstance(desc,dict) or 'result' not in desc:continue
        path=OUT/desc['result']
        if path.exists():records.append(json_read(path,{}))
    if not records:
        log('No completed training arms yet; only diagnostic report')
        atomic_json(OUT/'summary.json',{'diagnostic':json_read(OUT/'diagnostic_v4.json',{}),'failures':state['failures']})
        return
    # This operation intentionally occurs only after ALL training and selection.
    iid_np,ood_np=generate_final_reference()
    iid=as_tensor(iid_np)
    ood=as_tensor(ood_np) if len(ood_np) else None
    summary=[]
    for r in records:
        name=f"{r['seed']}_n{r['count']}_{r['method']}"
        final_result=OUT/(name+'_final.json')
        if final_result.exists():
            summary.append(json_read(final_result,{}));continue
        model=DynamicsGNN().to(DEVICE)
        model.load_state_dict(torch.load(CKPTS/r['checkpoint'],map_location=DEVICE,weights_only=True))
        data={'name':name,'seed':r['seed'],'count':r['count'],'method':r['method'],
              'best_val_rollout_mse':r['best_val_rollout_mse'],'best_epoch':r['best_epoch']}
        for split,tensor in [('iid',iid),('ood',ood)]:
            if tensor is None:continue
            try:
                d,_=evaluate(model,tensor,r['method'],FINAL_EVALUATION_SUBSTEPS)
                data[split]=d
            except Exception as e:data[split]={'failure':str(e)}
        summary.append(data)
        atomic_json(final_result,data)
        log('Final:',name,'IID',data.get('iid',{}).get('final_relative_l2_pct','failed'))
    atomic_json(OUT/'summary.json',{'results':summary,'diagnostic':json_read(OUT/'diagnostic_v4.json',{}),
                                     'failures':state['failures']})
    with (OUT/'summary_table.csv').open('w',newline='',encoding='utf8') as f:
        fields=['name','seed','train_count','method','best_val_mse','iid_final_rel_pct','ood_final_rel_pct']
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for r in summary:
            wr.writerow({'name':r['name'],'seed':r['seed'],'train_count':r['count'],'method':r['method'],
                         'best_val_mse':r['best_val_rollout_mse'],
                         'iid_final_rel_pct':r.get('iid',{}).get('final_relative_l2_pct'),
                         'ood_final_rel_pct':r.get('ood',{}).get('final_relative_l2_pct')})
    grouped={}
    for r in summary:
        d=r.get('iid',{})
        v=d.get('final_relative_l2_pct')
        if isinstance(v,(int,float)) and np.isfinite(v):
            grouped.setdefault((r['count'],r['method']),[]).append(float(v))
    aggregate=[]
    for (n,method),values in sorted(grouped.items()):
        aggregate.append({'train_count':n,'method':method,'seeds':len(values),
                          'iid_final_mean_pct':float(np.mean(values)),
                          'iid_final_sample_std_pct':float(np.std(values,ddof=1)) if len(values)>1 else None})
    atomic_json(OUT/'aggregate.json',aggregate)
    with (OUT/'aggregate.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=['train_count','method','seeds','iid_final_mean_pct','iid_final_sample_std_pct'])
        wr.writeheader();wr.writerows(aggregate)
    tex=[r'\begin{table}[htbp]',r'\centering',
         r'\caption{Final-time relative $L^2$ errors on independent IID test trajectories.}',
         r'\begin{tabular}{lrrr}',r'\hline',
         r'Method & Training trajectories & Seeds & Error (\%) \\',r'\hline']
    for row in aggregate:
        v=f"{row['iid_final_mean_pct']:.2f}"
        if row['iid_final_sample_std_pct'] is not None:
            v+=f" $\\pm$ {row['iid_final_sample_std_pct']:.2f}"
        tex.append(f"{row['method'].upper()} & {row['train_count']} & {row['seeds']} & {v} " + r"\\")
    tex.extend([r'\hline',r'\end{tabular}',r'\label{tab:final_gnn}',r'\end{table}'])
    (OUT/'results_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf8')
    for split in ('iid','ood'):
        fig,ax=plt.subplots(figsize=(9,5))
        for r in summary:
            values=r.get(split,{}).get('rel_time_pct')
            if values and r['count']==24 and r['seed']==SEEDS[0]:
                ax.plot(times,values,label=r['method'])
        if ax.lines:
            ax.set(xlabel='Time',ylabel='Relative L2 error (%)',title='New '+split.upper()+' trajectories')
            ax.grid(alpha=.3);ax.legend();fig.tight_layout()
            fig.savefig(OUT/('final_'+split+'_rollout.png'),dpi=170)
        plt.close(fig)
    lines=['# Overnight GNN experiment — automatically generated results', '',
           '**Status:** finished with results available below; inspect failures and incomplete arms before publication.', '',
           '## Study design',
           '- A pure observational GNN learns time derivatives from 64×64 velocity fields. ',
           '- No governing Burgers RHS enters the training model or loss.',
           '- Pretraining: finite-difference velocity derivatives estimated from snapshots.',
           '- Fine tuning: four-step autoregressive loss using Euler, RK2, or RK4, fixed identical substep count.',
           '- For each random seed, equal-size training subsets share the same warmup initialization for each integration method.',
           '- New IID and OOD test sets are simulated only after model selection. OOD has larger amplitudes and an additional Fourier mode.',
           '- Reported relative L2 errors are measured against a discrete numerical reference, not the exact continuous PDE.',
           '- **Interpretation:** integrator comparisons include differences during training; do not attribute changes to numerical truncation error alone.',
           '', '## Existing V4 numerical convergence diagnostic (development data)', '']
    diag=json_read(OUT/'diagnostic_v4.json',{})
    for sub in RK4_DIAGNOSTIC_SUBSTEPS:
        x=diag.get(str(sub),{});
        if 'final_relative_l2_pct' in x:
            lines.append(f'- RK4/{sub}: final relative L2 = {x["final_relative_l2_pct"]:.3f}%')
    for key,val in diag.get('inter_resolution_difference_pct',{}).items():
        lines.append(f'- Different numerical resolutions {key}: {val:.3f}% of reference norm')
    lines+=['','## Independent final test results','',
            '| Arm | Train size | Method | Best validation MSE | IID final error | OOD final error |',
            '|---|---:|---|---:|---:|---:|']
    def fmt(x):return f'{x:.3f}%' if isinstance(x,(int,float)) else 'N/A'
    for r in summary:
        lines.append(f'| {r["name"]} | {r["count"]} | {r["method"]} | '
                     f'{r["best_val_rollout_mse"]:.6g} | '
                     f'{fmt(r.get("iid",{}).get("final_relative_l2_pct"))} | '
                     f'{fmt(r.get("ood",{}).get("final_relative_l2_pct"))} |')
    lines+=['','## Aggregated independent-seed results','',
            '| Train trajectories | Method | Seeds | IID error mean | Sample SD |',
            '|---:|---|---:|---:|---:|']
    for r in aggregate:
        std=(f"{r['iid_final_sample_std_pct']:.3f}%" if r['iid_final_sample_std_pct'] is not None else 'N/A')
        lines.append(f"| {r['train_count']} | {r['method']} | {r['seeds']} | "
                     f"{r['iid_final_mean_pct']:.3f}% | {std} |")
    lines+=['','## Caveats',
            '- The original V2/V3 test trajectories were used in development and must not be treated as a fresh final test.',
            '- Hyperparameters and sample sizes are pragmatic, not guaranteed to be globally optimal.',
            '- Comparing Euler, RK2 and RK4 at equal substep count does **not** equalize function evaluations or wall-clock compute.',
            '- A small number of seeds limits statistical confidence; do not claim significance without uncertainty analysis.',
            '- RK4 integration convergence must be assessed independently of model predictive error.',
            '- This study is an adaptation inspired by prior GNN-PDE work, not an exact replication of any published experiment.',
            '', '## Output files','- `summary_table.csv`, `summary.json`, `diagnostic_v4.json`, `aggregate.csv`',
            '- `results_table.tex`: generated LaTeX result table',
            '- `final_iid_rollout.png`, `final_ood_rollout.png` (if applicable)',
            '- `checkpoints/` and one JSON result per trained arm',
            '', '## Failures / skipped arms', '',
            '```json',json.dumps(state['failures'],indent=2,ensure_ascii=False),'```']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    log('REPORT READY:',OUT/'REPORT.md')


def main():
    log('Starting on',DEVICE,'| V2 data valid | 64x64 |',sum(p.numel() for p in DynamicsGNN().parameters()),'params')
    log('Existing V4 model:',V4_CHECKPOINT,'exists=',V4_CHECKPOINT.exists())
    diagnostic()
    arms=[(seed,24,m) for seed in SEEDS for m in METHODS]
    arms += [(seed,n,'rk4') for seed in SEEDS for n in (6,12)]
    for seed,n,m in arms:
        if elapsed()>MAX_HOURS:break
        name=key(seed,n,m)
        if name in state['completed']:
            log('SKIP already completed:',name);continue
        try:train_arm(seed,n,m)
        except Exception as e:
            state['failures'][name]=str(e)
            save();log('ERROR in',name,':',e)
            traceback.print_exc()
    make_report()
    log('ALL DONE. Check:',OUT/'REPORT.md')

if __name__=='__main__':
    main()
