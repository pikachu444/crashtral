"""Post-audit step driver, invoked explicitly after release. No auto-submit or test evaluation."""
import hashlib,json,math,time,random,os,subprocess,sys
from pathlib import Path
import torch
from .optim import multiplier,Stopping,update,make_optim
from .fields import augment,body
from .objective import losses,WEIGHTS
from .geometry import routing
from .model import Armadillo

def check_release(config):
 if config.get('hold',True) or config.get('pending_full_audit',True):
  raise RuntimeError('training on hold pending fidelity audit')
 if not config.get('release_id'):raise RuntimeError('missing approved release')

def train_val_only(train,val,e):
 if train.split!='train' or val.split!='val':raise ValueError('train/val only')
 allowed=lambda ds:{r.run_id for r in ds.runs}
 tr,va=allowed(train),allowed(val)
 if not tr or not va or tr&va or not all(k.startswith(e+'_')for k in tr|va):
  raise ValueError('dataset overlap or unexpected example')

def usable(t):
 return torch.where((t>0)&((t*2-(t*2).round()).abs()<.02))[0].tolist()

@torch.inference_mode()
def full_validation(model,ds,norm,route,device):
 if ds.split!='val':raise ValueError('no test during selection')
 values=[];model.eval()
 for i in range(len(ds)):
  s=n=0.
  for j in usable(ds.times(i)):
   q=ds.sample(i,j).to(device);r=route(q.mesh)
   z=model(q,norm,r);truth=q.targets['displacement']
   pred=norm.physical(z,q.time)['displacement'];k=body(q.mesh)
   s+=float((pred[k]-truth[k]).double().square().sum());n+=float(truth[k].double().square().sum())
  if n<=0:raise ValueError('undefined relative L2')
  values.append(100*math.sqrt(s/n))
 return sum(values)/len(values)

def run(config,train,val,stat,example,size,seed,lr,folder,source_commit,split_sha,rate_proof=None,device='cuda',pilot=False):
 check_release(config)
 train_val_only(train,val,example)
 c=config['base'];spec=config['crashtral']
 if config.get('loss_validation_approved') is not True:raise RuntimeError('validation decision required')
 assert spec['loss']==WEIGHTS and c['batch']==4 and lr in c['pilot_lr']
 if pilot:
  assert example in c['pilot_examples'] and seed==c['pilot_seed']
 else:
  assert seed in config['primary_seeds'][example]
  assert rate_proof and rate_proof['lr']==lr and rate_proof['size']==size and set(rate_proof['examples'])==set(c['pilot_examples'])
 assert source_commit and split_sha==c['split_sha']
 if os.name=='nt':
  import psutil
  if psutil.virtual_memory().available<config['require_pc_ram_free_gib']*2**30:raise RuntimeError('FE memory reserve')
 d=Path(folder);d.mkdir(exist_ok=False,parents=True)
 cap=c['pilot_steps'] if pilot else c['cap'];t0=time.monotonic()
 args=dict(config=config,example=example,size=size,lr=lr,pilot=pilot,seed=seed,code=source_commit,split=split_sha,
           rate_proof=rate_proof,torch=torch.__version__,stats={k:v.tolist()for k,v in vars(stat).items()})
 blob=json.dumps(args,sort_keys=True,allow_nan=False)
 (d/'run.json').write_text(json.dumps(dict(config=args,config_sha256=hashlib.sha256(blob.encode()).hexdigest())))
 torch.manual_seed(seed);rng=random.Random(seed)
 model=Armadillo(size,spec['K']).to(device);st=stat.to(device);opts=make_optim(model,lr,config)
 gpu=str(device).startswith('cuda');mixed=gpu and not torch.cuda.is_bf16_supported()
 scaler=torch.amp.GradScaler('cuda') if mixed else None
 if gpu:torch.cuda.reset_peak_memory_stats()
 stop=Stopping(dict(c,cap=cap));cache={}
 def route(m):
  if m.key not in cache:cache[m.key]=routing(m,spec['K'])
  return cache[m.key]
 reason='pilot_budget' if pilot else 'step_cap';samples=0
 for step in range(1,cap+1):
  if os.name=='nt' and psutil.virtual_memory().available<config['require_pc_ram_free_gib']*2**30:
   reason='ram_hold';break
  model.train()
  for _ in range(c['batch']):
   i=rng.randrange(len(train));q=train.sample(i,rng.choice(usable(train.times(i))))
   base=route(q.mesh);tensor_route={k:v.to(device)for k,v in base.items()}
   q,T=augment(q,rng,config.get('mirror_axes',{}).get(example));q=q.to(device);T=T.to(device)
   with torch.autocast('cuda',enabled=gpu,dtype=torch.float16 if mixed else torch.bfloat16):
    pred=model(q,st,tensor_route,T)
   value,terms=losses(q,pred,st,tensor_route,T)
   loss=value/c['batch']
   (scaler.scale(loss) if scaler else loss).backward();samples+=1
  grad=update(model,opts,step,cap,scaler)
  if not math.isfinite(grad):raise FloatingPointError('optimizer update skipped')
  if step%c['every'] and step!=cap:continue
  metric=full_validation(model,val,st,route,device);why=stop.check(step,metric)
  if stop.best_step==step and not pilot:
   tmp=d/'best.next';torch.save(dict(weights=model.state_dict(),step=step,config_hash=hashlib.sha256(blob.encode()).hexdigest()),tmp);tmp.replace(d/'best.pt')
  with (d/'train.jsonl').open('a')as log:
   print(json.dumps(dict(step=step,samples=samples,lr=lr*multiplier(step,cap),val_rel_pct=metric,stale=stop.stale)),file=log)
  if why and not pilot:reason=why;break
 result=dict(stop=reason,steps=samples//c['batch'],samples=samples,cap=cap,best_step=stop.best_step,best=stop.best if stop.best_step else None,
             seconds=time.monotonic()-t0,peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
 (d/'fit.json').write_text(json.dumps(result,allow_nan=False))
 return result
