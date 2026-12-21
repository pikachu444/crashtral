"""Appendix A.2. Precompute connectivity and routing on CPU; no response values."""
from collections import defaultdict,Counter
from itertools import combinations
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def hilbert(x,bits=12):
 # 3D axes to transposed Hilbert integer (Skilling).
 x=x.copy()
 for b in range(bits-1,0,-1):
  v=1<<b;low=v-1
  for i in range(3):
   a=(x[:,i]&v)!=0;t=(x[:,0]^x[:,i])&low
   x[a,0]^=low;x[~a,0]^=t[~a];x[~a,i]^=t[~a]
 x[:,1]^=x[:,0];x[:,2]^=x[:,1]
 t=np.zeros(len(x),dtype=np.int64)
 for b in range(bits-1,0,-1):t[(x[:,2]&(1<<b))!=0]^=(1<<b)-1
 x^=t[:,None];h=np.zeros(len(x),dtype=np.int64)
 for b in range(bits-1,-1,-1):
  for i in range(3):h=(h<<1)|((x[:,i]>>b)&1)
 return h

def dual(x,f,part):
 lookup=defaultdict(list);c=x[f].mean(1)
 for i,row in enumerate(f.tolist()):
  for a,b in zip(row,row[1:]+row[:1]):
   if a!=b:lookup[int(part[i]),min(a,b),max(a,b)].append(i)
 edges=[(i,j,a,b)for (_,a,b),ids in lookup.items()for i,j in combinations(ids,2) if i!=j]
 if not edges:return csr_matrix((len(f),len(f)))
 i,j,a,b=np.asarray(edges).T;mid=(x[a]+x[b])*.5
 w=np.linalg.norm(c[i]-mid,axis=1)+np.linalg.norm(c[j]-mid,axis=1)
 g=csr_matrix((w,(i,j)),shape=(len(f),len(f)))
 return g+g.T

def components(g,ids):
 n,b=connected_components(g[ids][:,ids],directed=False)
 return [ids[b==i]for i in range(n)]
def split(g,ids,K):
 h=g[ids][:,ids];l=(len(ids)+K-1)//K;n=round(len(ids)*(l//2)/l)
 dist=lambda i:dijkstra(h,indices=int(i),directed=False)
 far=dist(np.argmin(np.diff(h.indptr)));best=None
 for _ in range(3):
  p=int(far.argmax());a=dist(p);b=dist(a.argmax())
  order=np.argsort(a-b,kind='stable')
  left,right=sorted_ids=(np.sort(ids[order[:n]]),np.sort(ids[order[n:]]))
  regions=components(g,left)+components(g,right)
  if len(regions)==2:return regions
  score=len(regions),g[left][:,right].nnz
  if best is None or score<best[0]:best=(score,regions)
  far=np.minimum(far,np.minimum(a,b)) if _ else np.minimum(a,b)
 return best[1]

def patches(g,c,K):
 if K<1:raise ValueError('K must be positive')
 todo=components(g,np.arange(len(c)));parts=[]
 while todo:
  ids=todo.pop()
  if len(ids)<=K:parts.append(ids)
  else:todo.extend(split(g,ids,K))
 i,j=g.nonzero();edges=i<j
 while True:
  owner=np.empty(len(c),int)
  for u,v in enumerate(parts):owner[v]=u
  links=Counter((min(a,b),max(a,b))for a,b in zip(owner[i[edges]],owner[j[edges]]) if a!=b and len(parts[a])+len(parts[b])<=K)
  if not links:break
  a,b=min(links,key=lambda x:(-links[x],parts[x[0]][0],parts[x[1]][0]))
  parts[a]=np.sort(np.r_[parts[a],parts[b]]);parts.pop(b)
 h=hilbert(np.rint((c-c.min(0))*4095/max(np.ptp(c,axis=0).max(),1.e-9)).astype(np.int64))
 result=[]
 for ids in sorted(parts,key=lambda a:a[0]):
  d=dijkstra(g[ids][:,ids],directed=False)
  assert np.isfinite(d).all()
  curr=np.argmin(h[ids]);walk=[]
  for k in range(len(ids)):
   walk.append(ids[curr]);d[:,curr]=np.inf;curr=d[curr].argmin()
  result.append(np.array(walk))
 return result

def triangle2(p,a,b,c):
 # Exact point-to-triangle squared distance including outside projections and degenerate edges.
 ab=b-a;ac=c-a;ap=p-a;n=np.cross(ab,ac)
 dot=lambda u,v:np.einsum('ij,ij->i',u,v)
 n2=dot(n,n);inside=n2>1.e-20
 d=dot(ap,n)**2/np.maximum(n2,1.e-20)
 best=np.full(len(p),np.inf)
 for u,v in ((a,b),(b,c),(c,a)):
  e=v-u;z=p-u;inside&=dot(np.cross(e,z),n)>=-1.e-12
  z=z-e*np.clip(dot(e,z)/np.maximum(dot(e,e),1.e-20),0,1)[:,None]
  best=np.minimum(best,dot(z,z))
 return np.where(inside,d,best)

def barrier_distance(x,shells):
 # A nearest vertex is an upper bound. Bounding balls prune triangle checks.
 if len(shells)==0:raise ValueError('no moving impactor')
 tri=np.concatenate((shells[:,[0,1,2]],shells[:,[0,2,3]]))
 pts=x[tri];mid=pts.mean(1);rad=np.linalg.norm(pts-mid[:,None],axis=-1).max(1)
 best=cKDTree(x[np.unique(shells)]).query(x)[0];tree=cKDTree(mid)
 for i in range(0,len(x),192):
  y=x[i:i+192];buf=best[i:i+192]
  js=tree.query_ball_point(y,buf+max(rad)+1.e-7)
  a=np.repeat(np.arange(len(y)),[len(v)for v in js]);b=np.concatenate(js).astype(int)
  keep=np.linalg.norm(y[a]-mid[b],axis=-1)<=buf[a]+rad[b]+1.e-7
  a,b=a[keep],b[keep]
  np.minimum.at(buf,a,np.sqrt(triangle2(y[a],*pts[b].transpose(1,0,2))))
 return best

def routing(mesh,K=128):
 x=mesh.coords.detach().cpu().double().numpy();f=mesh.shells.cpu().numpy()
 part=mesh.part_id.cpu().numpy();conn=mesh.pairs.cpu().numpy()
 c=x[f].mean(1);g=dual(x,f,part);p=patches(g,c,K);n=len(p)
 pe=np.empty(len(f),int);slots=pe.copy()
 for j,w in enumerate(p):pe[w]=j;slots[w]=j*K+np.arange(len(w))
 assert len(np.unique(slots))==len(f)
 labels,pp=np.unique([part[a[0]]for a in p],return_inverse=True)
 pc=np.stack([c[a].mean(0)for a in p]);bc=np.stack([x[np.unique(f[part==a])].mean(0)for a in labels])
 pairs=np.unique(np.stack([f.ravel(),np.repeat(pe,4)],1),axis=0);node,patch=pairs.T
 nb=np.full((len(f),4),-1);nb[:,0]=pe
 w=np.zeros_like(nb,dtype=float);smooth=np.zeros((n,n))
 for a in range(len(labels)):
  ii=np.where(pp==a)[0];jj=np.where(pp[pe]==a)[0];d=cdist(c[jj],pc[ii])
  d[ii[None,:]==pe[jj,None]]=np.inf;k=min(3,len(ii)-1)
  if k:nb[jj,1:k+1]=ii[np.argsort(d,axis=1,kind='stable')[:,:k]]
  dd=cdist(pc[ii],pc[ii]);s0=np.median(np.sort(dd,axis=1)[:,1])if len(ii)>1 else 1.
  kernel=np.exp(-.5*(dd/max(s0,1.e-6))**2);kernel[dd>2*s0]=0
  smooth[np.ix_(ii,ii)]=kernel/kernel.sum(1,keepdims=True)
 w=np.where(nb>=0,1/(1.e-6+np.linalg.norm(pc[nb]-c[:,None],axis=-1)),0.)
 w=w/w.sum(1,keepdims=True)
 local=np.zeros((len(conn),n),bool);close=np.zeros((len(f),2),int);present=np.zeros_like(close,dtype=bool)
 if len(conn):
  for j,ends in enumerate(conn):local[j,patch[np.isin(node,ends)]]=True
  assert local.any(1).all()
  center=x[conn].mean(1);d,j=cKDTree(center).query(c,k=2)
  present=d<=30.;close=np.where(present,j,0)
 bd=barrier_distance(x,f[part==2])
 def radius(group,delta,size):
  den=np.bincount(group,minlength=size);s=np.bincount(group,weights=np.square(delta).sum(1),minlength=size)
  return np.sqrt(s/den).clip(min=1.e-5)
 return {k:torch.as_tensor(v,dtype=torch.float32 if np.issubdtype(v.dtype,np.floating)else None)
         for k,v in dict(pe=pe,pp=pp,pc=pc,bc=bc,slots=slots,ni=node,pi=patch,
         neighbors=nb.clip(min=0),weights=w,smooth=smooth,local=local,close=close,present=present,barrier=bd,
         patch_r=radius(patch,x[node]-pc[patch],n),part_r=radius(pp[patch],x[node]-bc[pp[patch]],len(bc))).items()}
