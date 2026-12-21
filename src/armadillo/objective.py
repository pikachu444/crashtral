"""Five terms of Appendix A.1; coordinates and Kabsch use physical length units."""
import torch
from .fields import valid_shells,body
from itertools import combinations

WEIGHTS={'disp':1.,'res':1.,'edge':30.,'vm':.036,'ps':.054}
def mean_index(value,index,n):
 total=value.new_zeros((n,)+value.shape[1:]).index_add_(0,index,value)
 counts=torch.bincount(index,minlength=n).to(total.dtype).clamp_min(1)
 return total/counts.reshape((-1,)+(1,)*(value.ndim-1))
def blend(values,route,num_nodes):
 return mean_index(values,route['ni'],num_nodes)

@torch.no_grad()
def fitted(x,u,r):
 # Each patch uses one copy of each incident node. Average the overlapping fits.
 i,p=r['ni'],r['pi'];n=len(r['pp'])
 a=x[i].double();b=a+u[i].double()
 cx=mean_index(a,p,n);cy=mean_index(b,p,n)
 left=a-cx[p];right=b-cy[p]
 h=mean_index(left[:,:,None]*right[:,None,:],p,n)
 U,_,Vh=torch.linalg.svd(h)
 d=torch.ones_like(U[:,0]);d[:,-1]=torch.linalg.det(U@Vh).sign()
 R=(U*d[:,None,:])@Vh
 aligned=(left[:,None,:]@R[p]).squeeze(1)+cy[p]
 return blend(aligned-a,r,len(x)).to(x.dtype)
def unique_pairs(shells):
 pairs=shells[:,list(combinations(range(4),2))].reshape(-1,2).sort(1).values
 return torch.unique(pairs[pairs[:,0]!=pairs[:,1]],dim=0)
def losses(q,pred,stat,rt,transform=None,weights=WEIGHTS):
 mesh=q.mesh;u=q.targets['displacement'];good=valid_shells(mesh,q.targets.get('active'))
 mask=body(mesh)
 if not mask.any():raise ValueError('no deformable nodes')
 y=stat.normalize(q.targets,q.time,transform)
 _,s=stat.at(q.time,transform)
 err=pred['displacement'].float()-y['displacement']
 rest=(u-fitted(mesh.coords,u,rt))/s
 terms=dict(disp=err[mask].square().mean(),res=(pred['residual'][mask]-rest[mask]).square().mean())
 # Eq. (9) uses a sum over coordinates and one count per unordered pair.
 pairs=unique_pairs(mesh.shells[good]);zero=err[mask].sum()*0.
 terms['edge']=(err[pairs[:,0]]-err[pairs[:,1]]).square().sum(1).mean() if len(pairs) else zero
 for name,field in [('vm','von_mises'),('ps','plastic_strain')]:
  terms[name]=(pred[field][good].float()-y[field][good]).square().mean() if good.any() else zero
 total=sum(weights[k]*v for k,v in terms.items())
 if not torch.isfinite(total):raise FloatingPointError('nonfinite loss')
 return total,terms

