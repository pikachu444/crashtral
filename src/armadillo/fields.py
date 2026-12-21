"""Physical units mm, ms, GPa. Fit with training information only."""
from dataclasses import dataclass,replace
import torch
def valid_shells(mesh,active=None):
 good=mesh.material_id!=3
 if active is None:return good
 if active.shape!=good.shape:raise ValueError('element activity shape')
 return good & active.bool()
def body(mesh):
 ids=mesh.shells[valid_shells(mesh)].flatten()
 return torch.zeros(len(mesh.coords),dtype=torch.bool,device=ids.device).scatter_(0,ids,True)

def ticks(ts):
 j=(ts*2).round().long()
 if ((ts-j*.5).abs()>.01).any(): raise ValueError('Non-standard time, supply the registered physical grid')
 return j

@dataclass
class Norm:
 mu:torch.Tensor
 s:torch.Tensor
 vm:torch.Tensor
 eps:torch.Tensor
 def to(self,device):
  return Norm(*(v.to(device) for v in vars(self).values()))
 def at(self,t,transform=None):
  j=ticks(t).reshape(())
  if j<0 or j>=len(self.s) or self.s[j]<=0:raise ValueError('Time outside training support')
  mu=self.mu[j]
  if transform is not None:mu=mu@transform.T
  return mu,self.s[j]
 def normalize(self,y,t,transform=None):
  mu,s=self.at(t,transform)
  return dict(displacement=(y['displacement']-mu)/s,von_mises=(y['von_mises']-self.vm[0])/self.vm[1],
              plastic_strain=(torch.asinh(y['plastic_strain']/.001)-self.eps[0])/self.eps[1])
 def physical(self,z,t,transform=None):
  mu,s=self.at(t,transform)
  return dict(displacement=z['displacement']*s+mu,von_mises=z['von_mises']*self.vm[1]+self.vm[0],
              plastic_strain=.001*torch.sinh(z['plastic_strain']*self.eps[1]+self.eps[0]))
 @classmethod
 def fit(cls,data):
  if data.split!='train' or not len(data):raise ValueError('training split required')
  acc={};mom=torch.zeros(2,3,dtype=torch.double)
  for i in range(len(data)):
   q=data.sample(i,slice(None));t=q.time
   ix=(t>0)&((t*2-(t*2).round()).abs()<.02)
   ticks0=ticks(t[ix]);assert len(ticks0)==len(torch.unique(ticks0))
   if not ix.any():raise ValueError('empty train trajectory')
   u=q.targets['displacement'][ix][:,body(q.mesh)].double()
   assert torch.isfinite(u).all()
   for key,row in zip(ticks0.tolist(),u):
    v=acc.setdefault(key,torch.zeros(5,dtype=torch.double))
    v[0]+=len(row);v[1:4]+=row.sum(0);v[4]+=row.square().sum()
   for n,f in enumerate(['von_mises','plastic_strain']):
    z=q.targets[f][ix][:,valid_shells(q.mesh)]
    if 'active' in q.targets:z=z[q.targets['active'][ix][:,valid_shells(q.mesh)].bool()]
    z=z.double()
    if n:z=torch.asinh(z/.001)
    assert torch.isfinite(z).all()
    mom[n]+=torch.stack([z.new_tensor(z.numel()),z.sum(),z.square().sum()])
  mu=torch.zeros(max(acc)+1,3);scale=torch.zeros(len(mu))
  for j,v in acc.items():
   m=v[1:4]/v[0];mu[j]=m;scale[j]=((v[4]/v[0]-m.square().sum())/3).clamp_min(1.e-16).sqrt()
  assert (mom[:,0]>0).all()
  m=mom[:,1]/mom[:,0];std=(mom[:,2]/mom[:,0]-m.square()).clamp_min(1.e-16).sqrt()
  return cls(mu,scale,*torch.stack([m,std],1).float())

def transform_sample(q,rot):
 # Reflections reverse handedness. Preserve the physical orientation of each shell.
 sh=q.mesh.shells
 if torch.linalg.det(rot)<0:sh=sh[:,[0,3,2,1]]
 mesh=replace(q.mesh,coords=q.mesh.coords@rot.T,shells=sh,key=q.mesh.key+str(rot.tolist()))
 return replace(q,mesh=mesh,targets=dict(q.targets,displacement=q.targets['displacement']@rot.T))

def augment(q,rng,sym_axis=None):
 # Rigid change of coordinates around the impact axis. No label interpolation.
 import math
 a=math.radians(rng.uniform(-2.,2.));c,s=math.cos(a),math.sin(a)
 r=q.time.new_tensor([[c,-s,0],[s,c,0],[0,0,1]])
 if sym_axis is not None and rng.random()<.5:
  if sym_axis not in (0,1):raise ValueError('unsupported mirror')
  r[:,sym_axis]*=-1
 return transform_sample(q,r),r

