"""Unit and integration checks. Synthetic FE surfaces only."""
from context import *
import math,unittest,random
import numpy as np
from crashbench.data.schema import Mesh,Sample,PARAM_DIM
from armadillo.fields import *
from armadillo.geometry import routing,dual,connected_components
from armadillo.model import Armadillo,rope,rotate,motion,features,connector_features
from armadillo.objective import *
from armadillo.optim import *
torch.set_num_threads(1)
cfg=rd(V/'conf/protocol_v3.json')
def synthetic():
 xs=[];faces=[];part=[];node=[]
 for j,z,width in [(1,0.,4),(3,1.,2),(2,3.,2)]:
  n=len(xs)
  for y in range(width):
   for x in range(width):xs.append([x*1.,y*1.,z]);node.append(j)
  for y in range(width-1):
   for x in range(width-1):
    a=n+y*width+x;faces.append([a,a+1,a+1+width,a+width]);part.append(j)
 v=torch.tensor(xs);f=torch.tensor(faces);p=torch.tensor(part);idx=torch.tensor([[0,16],[5,19]])
 m=Mesh(v,f,p,torch.ones(len(f)),torch.tensor(node),torch.where(p==2,3,1),idx,torch.tensor(node)[idx],'dummy')
 q=Sample(m,torch.zeros(PARAM_DIM),torch.tensor(.5),dict(displacement=torch.zeros_like(v),von_mises=torch.zeros(len(f)),plastic_strain=torch.zeros(len(f))))
 st=Norm(torch.zeros(2,3),torch.ones(2),torch.tensor([0.,1.]),torch.tensor([0.,1.]))
 return q,st,routing(m,3)

class Test(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(7);self.q,self.st,self.r=synthetic();self.m=self.q.mesh
 def test_geodesic_hilbert_contiguity_cardinality_and_route(self):
  r=self.r;v=self.m;g=dual(v.coords.numpy(),v.shells.numpy(),v.part_id.numpy())
  self.assertAlmostEqual(float(g[0,1]),1.)
  for p in r['pe'].unique():
   ids=(r['pe']==p).nonzero().flatten()
   self.assertLessEqual(len(ids),3);self.assertEqual(connected_components(g[ids.numpy()][:,ids.numpy()])[0],1)
   self.assertEqual(v.part_id[ids].unique().numel(),1)
  self.assertEqual(len(torch.unique(r['slots'])),len(v.shells))
  self.assertTrue(all(torch.equal(r[k],t) for k,t in routing(v,3).items()))
  self.assertTrue((r['neighbors'][:,0]==r['pe']).all())
  pp=r['pp'];self.assertTrue(((pp[r['neighbors']]==pp[r['pe']][:,None])|(r['weights']==0)).all())
  torch.testing.assert_close(r['weights'].sum(1),torch.ones(len(v.shells)))
  self.assertTrue((r['smooth'][pp[:,None]!=pp[None,:]]==0).all())
  torch.testing.assert_close(r['smooth'].sum(1),torch.ones(len(pp)))
 def test_tool_distance_to_face_not_vertex(self):
  from armadillo.geometry import barrier_distance
  x=np.array([[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.],[1.,1.,3.],[3.,1.,0.]])
  np.testing.assert_allclose(barrier_distance(x,np.array([[0,1,2,3]])),[0,0,0,0,3,1])
  ef,nf,c=features(self.m,self.r);self.assertEqual(ef.shape[-1],27)
  self.assertTrue(torch.allclose(ef[:,-4:]*100,self.r['barrier'][self.m.shells]))
 def test_5_terms_inactive_and_rigid_masks(self):
  q=self.q;y=q.targets;mask=torch.zeros_like(self.m.part_id,dtype=torch.bool);mask[0]=mask[-1]=True
  y['active']=mask
  y['plastic_strain'][0]=.001*math.sinh(1.)
  p=dict(displacement=y['displacement'].clone(),residual=torch.ones_like(y['displacement']),von_mises=torch.full_like(y['von_mises'],99.),plastic_strain=torch.full_like(y['plastic_strain'],99.))
  p['displacement'][0,0]=1;p['displacement'][-1]=999;p['von_mises'][0]=2;p['plastic_strain'][0]=4
  val,t=losses(q,p,self.st,self.r)
  self.assertEqual(len(unique_pairs(self.m.shells[:1])),6)
  for k,expected in dict(disp=1/60,res=1,edge=.5,vm=4,ps=9).items():self.assertAlmostEqual(float(t[k]),expected,places=5)
  self.assertAlmostEqual(float(val),1/60+1+15+.036*4+.054*9,places=5)
  mask.zero_();_,t=losses(q,p,self.st,self.r)
  self.assertTrue(all(t[k]==0 for k in ['vm','ps','edge']))
 def test_kabsch_compose_off_center(self):
  x=self.m.coords
  r=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]])
  u=x@r.T-x+torch.tensor([4.,2.,-1.])
  torch.testing.assert_close(fitted(x,u,self.r),u,atol=1.e-5,rtol=1.e-6)
  a=torch.randn(6,3);b=torch.randn(6,3)
  torch.testing.assert_close(rotate(a,b,torch.tensor(1.),torch.ones(6)).norm(dim=1),a.norm(dim=1))
  torch.testing.assert_close(100*rotate(a,b,torch.tensor(1.),torch.ones(6)),rotate(100*a,b,torch.tensor(100.),100*torch.ones(6)),atol=2.e-4,rtol=1.e-5)
 def test_stats_inverse_time_and_symmetry(self):
  q=self.q;q.targets['displacement'][:,2]=torch.arange(len(self.m.coords))
  q.targets['plastic_strain'].fill_(.035)
  class Toy:
   split='train'
   def __len__(self):return 1
   def sample(self,i,j):
    return replace(q,time=torch.tensor([.5,1.]),targets={k:torch.stack([v,v*3])for k,v in q.targets.items()})
  st=Norm.fit(Toy());self.assertAlmostEqual(float(st.s[2]/st.s[1]),3.,places=5)
  z=st.physical(st.normalize(q.targets,q.time),q.time)
  for k in z:torch.testing.assert_close(z[k],q.targets[k])
  toy=Toy();toy.split='val'
  with self.assertRaises(ValueError):Norm.fit(toy)
  qq,r=augment(q,random.Random(4),1);self.assertLess(torch.det(r),0.)
  torch.testing.assert_close(qq.targets['displacement'],q.targets['displacement']@r.T)
  torch.testing.assert_close(transform_sample(qq,r.T).mesh.coords,q.mesh.coords)
 def test_rope_translation_invariance_and_joint_geometry(self):
  q=torch.randn(2,4,32);k=torch.randn_like(q);p=torch.randn(4,3)
  def logits(x):return rope(q,x)@rope(k,x).transpose(-1,-2)
  torch.testing.assert_close(logits(p),logits(p+5),atol=3.e-5,rtol=1.e-5)
  self.assertTrue(self.r['local'].any(1).all())
  far=self.m.coords.clone();far[-4:]+=70;f=routing(replace(self.m,coords=far),3)
  self.assertFalse(f['present'][-1].any())
  self.assertTrue(self.r['present'][0].all())
  _,nf,_=features(self.m,self.r)
  a=connector_features(self.m,nf);b=connector_features(self.m,nf,torch.tensor([2,3]),torch.ones(2,2))
  self.assertEqual(a.shape,(2,33));self.assertTrue((a[:,-2:]==0).all()and (b[:,-2:]==1).all())
 def test_trunk_readout_gradients_optimizer_clip(self):
  q=self.q;model=Armadillo('S',3);pred=model(q,self.st,self.r)
  torch.testing.assert_close(pred['displacement'],pred['rigid']+pred['u_quad']+.1*pred['h'])
  loss,_=losses(q,pred,self.st,self.r);loss.backward()
  for key in ['enc','pack','conn','exchange.0.query','exchange.1.read','layers.0.1','unpack','liif','element','near','h','quad','rigid']:
   self.assertGreater(sum(p.grad.abs().sum().item() for n,p in model.named_parameters()if n.startswith(key) and p.grad is not None),0.,key)
  opts=make_optim(model,.0003,cfg)
  self.assertIsInstance(opts[0],torch.optim.Muon);self.assertIsInstance(opts[1],torch.optim.AdamW)
  snapshot=model.layers[0][0].qkv.weight.detach().clone()
  self.assertTrue(math.isfinite(update(model,opts,1,1600)))
  self.assertFalse(torch.equal(snapshot,model.layers[0][0].qkv.weight))
  self.assertTrue(all(torch.isfinite(p).all()for p in model.parameters()))
 def test_schedule_locks_and_stopping(self):
  for cap in [1600,40000]:
   for step,rate in [(1,.01),(30,1.),(cap//2,1.),(cap,.1)]:self.assertAlmostEqual(multiplier(step,cap),rate)
  stop=Stopping(cfg['base'])
  self.assertIsNone(stop.check(30,.1));self.assertEqual(stop.stale,0)
  for i in range(200,1800,200):self.assertIsNone(stop.check(i,1.))
  self.assertEqual(stop.check(1800,1.),'early_stopping')
  self.assertEqual(Stopping(cfg['base']).check(40000,.2),'step_cap')
  self.assertEqual(pilot_choice(dict(E04={1:1.,2:2.},E08={1:2.,2:1.}),[1,2]),1)
 def test_release_stays_closed(self):
  from armadillo.trial import run,check_release
  with self.assertRaises(RuntimeError):check_release(cfg)
  with self.assertRaises(RuntimeError):run(cfg,None,None,None,'E04','S',41,.0003,None,None,None)
  self.assertTrue(cfg['hold'])
  self.assertEqual(cfg['crashtral']['loss'],WEIGHTS)
  self.assertEqual(cfg['base']['cap'],40000)
 def test_exact_gradient_reference(self):
  x=torch.nn.Parameter(torch.tensor([[.2,1.,.4],[-.5,.7,.2]]))
  ref=x.detach().clone();lr=.0003
  opt=MuonFP32([x],lr=lr,weight_decay=.05,adjust_lr_fn='match_rms_adamw')
  x.grad=torch.tensor([[2.,4.,1.],[.2,4.,9.]])
  u=x.grad.clone();u/=u.norm()
  for _ in range(5):
   h=u@u.T;u=3.4445*u-4.775*h@u+2.0315*h@h@u
  opt.step()
  torch.testing.assert_close(x,ref*(1-lr*.05)-.2*math.sqrt(3)*lr*u)
if __name__=='__main__':unittest.main(verbosity=2)
