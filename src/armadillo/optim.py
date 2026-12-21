"""Shared neural-model schedule. No dataset, dispatch, or submission primitives."""
import math
import torch

def multiplier(step,total,warmup=30):
 if not 0<step<=total or total<2*warmup or warmup<2:raise ValueError('invalid WSD step')
 if step<=warmup:return .01+.99*(step-1)/(warmup-1)
 if step<=total/2:return 1.
 return .1+.45*(1+math.cos(math.pi*(2*step/total-1)))

def groups(model):
 hidden=[];special=[];bias=[]
 for name,p in model.named_parameters():
  if not p.requires_grad:continue
  key=name.split('.')[0]
  if p.ndim<2 or name.endswith('offset'):bias.append(p)
  elif p.ndim==2 and key in ('layers','exchange','condition'):hidden.append(p)
  else:special.append(p)
 assert len(set(map(id,hidden+special+bias)))==sum(p.requires_grad for p in model.parameters())
 return hidden,special,bias

class MuonFP32(torch.optim.Muon):
 """Muon using FP32 Newton–Schulz iterations on ARM and non-BF16 GPUs."""
 @torch.no_grad()
 def step(self,closure=None):
  if closure is not None:raise ValueError('no closures')
  for group in self.param_groups:
   lr=group['lr'];beta=group['momentum']
   assert group['adjust_lr_fn']=='match_rms_adamw' and group['nesterov']
   for w in group['params']:
    if w.grad is None:continue
    g=w.grad.float()
    if g.ndim!=2:raise ValueError('Muon requires matrices')
    state=self.state[w]
    if 'momentum_buffer' not in state:state['momentum_buffer']=torch.zeros_like(g)
    buf=state['momentum_buffer']
    buf.mul_(beta).add_(g,alpha=1-beta)
    z=(1-beta)*g+beta*buf
    transpose=z.size(0)>z.size(1)
    if transpose:z=z.T
    z=z/z.norm().clamp_min(group['eps'])
    a,b,c=group['ns_coefficients']
    for _ in range(group['ns_steps']):
     gram=z@z.T
     z=a*z+(b*gram+c*(gram@gram))@z
    w.mul_(1-lr*group['weight_decay'])
    w.add_(z.T if transpose else z,alpha=-lr*.2*math.sqrt(max(w.shape)))

def make_optim(model,lr,cfg):
 hidden,special,bias=groups(model)
 mu_lr=lr*cfg['crashtral']['muon_lr_fraction_of_peak'][model.size]
 mu=MuonFP32(hidden,lr=mu_lr,momentum=.95,nesterov=True,ns_steps=5,weight_decay=.05,adjust_lr_fn='match_rms_adamw')
 adam=torch.optim.AdamW([dict(params=special,weight_decay=.05),dict(params=bias,weight_decay=0.)],
                        lr=lr,betas=(.9,.999))
 for op in (mu,adam):
  for g in op.param_groups:g['peak_lr']=g['lr']
 return mu,adam

def update(model,opts,step,total,scaler=None):
 if scaler is not None:
  for op in opts:scaler.unscale_(op)
 norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=scaler is None)
 for op in opts:
  for g in op.param_groups:g['lr']=g['peak_lr']*multiplier(step,total)
  if torch.isfinite(norm):
   if scaler is None:op.step()
   else:scaler.step(op)
  op.zero_grad(set_to_none=True)
 if scaler is not None:scaler.update()
 return float(norm)

def pilot_choice(scores,grid,examples=('E04','E08')):
 if set(scores)!=set(examples):raise ValueError('both validation pilots required')
 for r in scores.values():
  if sorted(r)!=sorted(grid) or not all(math.isfinite(x)and x>0 for x in r.values()):raise ValueError('incomplete grid')
 return min(grid,key=lambda lr:(sum(math.log(s[lr]/min(s.values())) for s in scores.values()),lr))
class Stopping:
 def __init__(self,cfg):
  self.cfg=cfg;self.stale=0;self.best=self.reference=float('inf');self.best_step=None;self.last=0
 def check(self,step,rel):
  c=self.cfg
  if step<=self.last or step>c['cap'] or not math.isfinite(rel):raise ValueError('invalid validation sequence')
  self.last=step
  if step<=c['warmup']:return None
  if rel<self.best:self.best,self.best_step=rel,step
  if rel<self.reference*(1-c['improve']):self.stale=0;self.reference=rel
  else:self.stale+=1
  if step==c['cap']:return 'step_cap'
  if self.stale>=c['patience']and step>=c['min_steps']:return 'early_stopping'
  return None
