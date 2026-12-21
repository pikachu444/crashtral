"""Post-audit Crashtral-lite shell operator. Each query is a disjoint vehicle."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from crashbench.data.schema import PARAM_DIM
from .objective import mean_index,blend
from .geometry import routing

def mlp(i,h,o):return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))

def rope(q,xyz):
 # q [heads, length, head_dim], rotate 5 pairs per Cartesian axis, keep remainder.
 n=q.size(-1)//6
 freq=2*math.pi/torch.logspace(math.log10(8.),math.log10(2048.),n,device=q.device)
 phi=(xyz.float().unsqueeze(-1)*freq).flatten(1)
 a,b=q[...,:6*n].float().reshape(*q.shape[:-1],3*n,2).unbind(-1)
 co,si=phi.cos(),phi.sin()
 y=torch.stack([a*co-b*si,a*si+b*co],-1).flatten(-2)
 return torch.cat((y.to(q.dtype),q[...,6*n:]),-1)

class Stream(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
  self.ff=mlp(d,{192:672,352:976}.get(d,d*3),d);self.norm=nn.LayerNorm(d,elementwise_affine=False)
  self.offset=nn.Parameter(torch.zeros(4,d))
 def forward(self,x,xyz,cond):
  a,b,c,d=(self.offset+cond).unbind(0)
  y=self.norm(x)*(1+a)+b
  q,k,v=self.qkv(y).reshape(len(x),3,-1,32).permute(1,2,0,3).unbind(0)
  att=F.scaled_dot_product_attention(rope(q,xyz),rope(k,xyz),v)
  x=x+self.proj(att.transpose(0,1).reshape_as(y))
  return x+self.ff(self.norm(x)*(1+c)+d)

class Exchange(nn.Module):
 """Local two-way exchange followed by global two-way exchange. No connector self block."""
 def __init__(self,d):
  super().__init__()
  self.query=nn.MultiheadAttention(d,d//32,batch_first=True)
  self.read=nn.MultiheadAttention(d,d//32,batch_first=True)
  self.norm=nn.LayerNorm(d)
 def forward(self,p,w,local):
  a,b=self.norm(p),self.norm(w)
  # Every connector has endpoints. Restrict the reverse read to attached patches only.
  wc=self.query(b,a,a,attn_mask=~local,need_weights=False)[0]
  mask=local.any(0)
  upd=self.read(a[mask],b,b,attn_mask=~local[:,mask].T.contiguous(),need_weights=False)[0]
  patch=torch.zeros_like(p);patch[mask]=upd.to(p.dtype)
  w=w+wc;p=p+patch
  a,b=self.norm(p),self.norm(w)
  keys=torch.cat([a,b])
  return p+self.read(a,b,b,need_weights=False)[0],w+self.query(b,keys,keys,need_weights=False)[0]

def rotate(points,axis,scale,radius):
 # Dimensionless rotation head. One unit corresponds to s(t) mm of tangential motion at RMS radius.
 angle=axis.float()*torch.atan2(scale.expand_as(radius),radius).unsqueeze(-1)
 th=angle.norm(dim=-1,keepdim=True)
 v=torch.linalg.cross(angle,points.float())
 return points+torch.sinc(th/math.pi)*v+.5*torch.sinc(th/(2*math.pi)).square()*torch.linalg.cross(angle,v)

def motion(x,r,part,patch,quad,scale):
 i,j=r['ni'],r['pi'];b=r['pp'][j];pc=r['pc'][j];bc=r['bc'][b]
 correction=r['smooth']@patch.float()
 local=x[i]-pc
 # Compose the local correction in deformed coordinates after the part motion.
 a=rotate(x[i]-bc,part[b,3:],scale,r['part_r'][b])
 head=rotate(local,part[b,3:],scale,r['part_r'][b])
 du=a-(x[i]-bc)+rotate(head,correction[j,3:],scale,r['patch_r'][j])-head
 rigid=du/scale+part[b,:3]+correction[j,:3]
 X,Y,Z=(local/r['patch_r'][j,None]).unbind(-1)
 basis=torch.stack([torch.ones_like(X),X,Y,Z,X*X,Y*Y,Z*Z,X*Y,X*Z,Y*Z],1)
 poly=(basis[:,None,:]@quad[j].float().reshape(-1,10,3)).squeeze(1)
 return blend(rigid,r,len(x)),blend(poly,r,len(x))

def features(mesh,r):
 x=mesh.coords;f=mesh.shells;v=x[f];c=v.mean(1);ids=f.flatten()
 normal=F.normalize(torch.linalg.cross(v[:,2]-v[:,0],v[:,3]-v[:,1]),dim=1)
 mat=F.one_hot(mesh.material_id,num_classes=4).float()
 ef=torch.cat(((v-c[:,None]).flatten(1)/4,(c-r['pc'][r['pe']])/32,normal,
               mesh.thickness[:,None],mat,r['barrier'][f]/100),1)
 nodeattr=mean_index(torch.cat([normal,mesh.thickness[:,None],mat],1).repeat_interleave(4,0),ids,len(x))
 nodeattr=torch.cat([F.normalize(nodeattr[:,:3],dim=1),nodeattr[:,3:]],1)
 nf=torch.cat(((x-x.mean(0))/100,r['barrier'][:,None]/100,nodeattr),1)
 return ef,nf,c

def connector_features(mesh,nf,types=None,properties=None):
 # Type zero is a two-node rigid link in the project generators. Stiffness/failure data need explicit presence masks.
 idx=mesh.pairs;v=mesh.coords[idx];span=(v[:,0]-v[:,1]).norm(dim=1,keepdim=True)
 if types is None:types=idx.new_zeros(len(idx))
 if properties is None:properties=span.new_full((len(idx),2),float('nan'))
 if properties.shape!=(len(idx),2) or types.shape!=(len(idx),):raise ValueError('joint features')
 return torch.cat((F.one_hot(types,num_classes=6).float(),span,(v-v.mean(1,keepdim=True)).flatten(1),
                   nf[idx,4:].flatten(1),torch.nan_to_num(properties),torch.isfinite(properties).float()),1)

class Armadillo(nn.Module):
 sizes={'S':(192,4),'M':(352,10)}
 def __init__(self,size='S',K=128):
  super().__init__();d,depth=self.sizes[size];self.size=size;self.K=K;self.d=d
  self.enc=mlp(27,64,16);self.pack=nn.Linear(K*16,d);self.condition=mlp(PARAM_DIM+15,d,d*4)
  self.layers=nn.ModuleList(nn.ModuleList([Stream(d),Stream(d),nn.Linear(d,d)]) for _ in range(depth))
  self.conn=mlp(33,64,d);self.exchange=nn.ModuleList([Exchange(d),Exchange(d)])
  self.part_norm=nn.LayerNorm(d);self.norm=nn.LayerNorm(d)
  self.rigid=nn.Linear(d,6);self.quad=nn.Linear(d,30)
  self.unpack=nn.Linear(d,K*16);self.liif=mlp(d+3,64,16)
  self.near=nn.Linear(d,16,bias=False);self.base=nn.Linear(12,16)
  self.h=mlp(16,64,3);self.element=mlp(16,64,2)
 def forward(self,q,stat,route=None,transform=None,types=None,properties=None):
  mesh=q.mesh;x=mesh.coords
  if mesh.tets is not None:raise ValueError('shell operator')
  if route is None:route=routing(mesh,self.K)
  r={k:v.to(x.device)for k,v in route.items()}
  if transform is not None:
   # The caller supplies the canonical route for a transformed sample.
   r.update(pc=r['pc']@transform.T,bc=r['bc']@transform.T)
  ef,nf,c=features(mesh,r)
  time=q.time.reshape(1);freq=math.pi*(2.**torch.arange(-6,1,device=x.device))
  cond=self.condition(torch.cat((q.params.flatten(),time/32,(time*freq).sin(),(time*freq).cos()))).view(4,-1)
  n=len(r['pp']);a=self.enc(ef)
  p=self.pack(a.new_zeros(n*self.K,16).index_copy(0,r['slots'],a).reshape(n,-1))
  connected=len(mesh.pairs)>0
  if connected:w=self.conn(connector_features(mesh,nf,types,properties))
  part=None
  for i,(patch_layer,part_layer,feedback)in enumerate(self.layers):
   if connected and i in (0,len(self.layers)//2):
    p,w=self.exchange[int(i>0)](p,w,r['local'])
   p=patch_layer(p,r['pc'],cond)
   pool=mean_index(p,r['pp'],len(r['bc']))
   part=part_layer(pool if part is None else (part+pool)*(.5**.5),r['bc'],cond)
   p=p+feedback(part)[r['pp']]
  p=self.norm(p);part=self.part_norm(part)
  element=self.unpack(p).view(-1,16)[r['slots']]
  adj=r['neighbors'];rel=(c[:,None]-r['pc'][adj])/r['patch_r'][adj,None]
  liif=self.liif(torch.cat((p[adj],rel),dim=-1))
  element=element+(r['weights'].unsqueeze(-1)*liif).sum(1)
  if connected:
   v=self.near(w)[r['close']];ok=r['present']
   element=element+(v*ok[:,:,None]).sum(1)/ok.sum(1,keepdim=True).clamp_min(1)
  z=mean_index(element.repeat_interleave(4,0),mesh.shells.flatten(),len(x))+self.base(nf)
  h=self.h(z);vm,ps=self.element(element).float().unbind(1)
  _,scale=stat.at(q.time,transform)
  with torch.autocast(device_type=x.device.type,enabled=False):
   rigid,quad=motion(x,r,self.rigid(part.float()),self.rigid(p.float()),self.quad(p.float()),scale)
   residual=quad+.1*h.float()
  return dict(displacement=rigid+residual,residual=residual,rigid=rigid,u_quad=quad,h=h.float(),von_mises=vm,plastic_strain=ps)

