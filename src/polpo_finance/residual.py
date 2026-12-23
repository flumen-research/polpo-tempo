import torch,math
from torch import nn
def design(x):
 d=x.diff();s=d.std(-1,keepdim=True).clamp_min(1e-6)
 z=((d-d.mean(-1,True))/s).clamp(-5,5)
 a=[torch.log(((x[...,k:]-x[...,:-k])/s).square().mean(-1).clamp_min(.02)/k)*.5 for k in (2,5,10,20)]
 a.extend([z[...,-j:].square().mean(-1).clamp_min(.01).log()*.5 for j in (5,12,21)])
 a.extend([(z[...,k:]*z[...,:-k]).mean(-1) for k in (1,2,5)])
 C=z@z.mT/z.size(-1)
 a.extend([C.square().mean(-1).sqrt(),z.abs().mean(-1),z.square().std(-1),torch.ones_like(C[...,0])*math.sqrt(32/z.size(-1))])
 for k in (1,5,12):
    b=z[...,k:]@z[...,:-k].mT/(z.size(-1)-k)
    a.append(b.square().mean(-1).sqrt())
 f=torch.stack(a,-1).clamp(-3,3)
 # Bartlett and excess lagged off-diagonal covariance. Avoid zero padding even at length 32.
 n=z.size(-1);v=z.size(-2);mask=1-torch.eye(v,device=x.device,dtype=x.dtype)
 L=[];lr=1.
 for k in range(1,13):
    b=z[...,k:]@z[...,:-k].mT/(n-k)
    lr=lr+2*(1-k/13)*b.diagonal(dim1=-2,dim2=-1)
    L.append((b.abs()*mask).amax(-1))
 lag=torch.stack(L,-1).amax(-1)
 lag=((lag-math.sqrt(2*math.log(12*v)/n))*4).clamp(0,1)*n/(n+40)
 g=torch.stack([.5*(1+(lr-1)*n/(n+60)).clamp(.15,5).log(),lag,lag.mean(1,True).expand_as(lag)],-1)
 # Standardized, variance-stabilized lag evidence. Cross-lag correlation
 # above a multiple-comparison noise floor; no diagonal pairs.
 w=z/(z.square().mean(1,True)+.25).sqrt()
 vals=[]
 for k in range(1,min(29,n-8)):
    left=w[...,k:];right=w[...,:-k]
    dot=left@right.mT
    den=left.square().sum(-1,True)*right.square().sum(-1,True).mT
    vals.append(((dot.abs()/den.clamp_min(1e-6).sqrt())*mask).amax(-1)*math.sqrt(n-k))
 sig=torch.stack(vals,-1).amax(-1)
 evidence=((sig-math.sqrt(2*math.log(max(2,v*(v-1)*len(vals)))))/3.0).clamp(0,1)
 panel=evidence.amax(1,True).expand_as(evidence)
 # Positive lag 2 and 5 autocovariances beyond those implied by lag 1.
 partial=(a[8]-a[7].square()+a[9]-a[7]**5)*.5
 persistent=(partial.mean(1,True)*5).clamp(0,1).expand_as(evidence)
 stable=(a[7].mean(1,True).abs()*4).clamp(0,1).expand_as(evidence)
 # Short and long cross-channel scale persistence, lag of squared shocks and sign asymmetry
 scale=z.square().mean(1,True)
 lagv=((scale[...,1:]-1)*(scale[...,:-1]-1)).mean(-1)
 vol=(scale[...,-12:].mean(-1).clamp_min(.05).log())
 d2=(z[...,1:].square()*z[...,:-1]).mean(-1)
 ss=(z.sign()@z.sign().mT/n).square().mean(-1)
 additional=torch.stack([lagv.expand_as(ss),vol.expand_as(ss),d2,ss],-1).clamp(-3,3)
 # Panel-level departures from short AR memory
 rho=torch.stack([(z[...,j:]*z[...,:-j]).mean((1,2)) for j in range(1,17)],-1)
 m=rho[:,0];p2=rho[:,1]-m.square()
 u=rho[:,2:6].mean(1)
 v0=rho[:,6:].mean(1)
 e0=u-sum(m**j for j in range(3,7))/4
 wide=torch.stack([m,rho[:,1],u,v0,4*p2,5*e0,m*math.sqrt(32/n),m.abs()*p2*10],-1).clamp(-3,3)
 return torch.cat((f,f.mean(1,True).expand_as(f),g,torch.stack([evidence,panel,partial,persistent,stable],-1),additional,wide[:,None].expand(-1,v,-1)),2),s

def center(par):
 c,a,m,amp,b,d,slow,gain,sd,tail=par
 p=a[...,None]**torch.arange(amp.size(-1),device=a.device)
 return (p.cumsum(-1)+gain[...,None]*p)*m[...,None]*sd
dynamic=("Echo","LinkShape","Kernel","Spatial","Joint","Robust")
balance=("MixBank","Coupling","Volume","Physical","Fence","Taper")
memory=("Retrain","Partial","Decay","Shrunk","Contrast")
spatial=memory+dynamic[3:]+balance[1:]
class Correct(nn.Module):
 def __init__(self,arm):
    super().__init__();self.arm=arm
    self.net=nn.Sequential(nn.Linear(54 if arm in memory[1:] else 46 if arm in balance[1:]+("Retrain",) else 42 if arm in dynamic or arm=="MixBank" or arm in ('LagScan','Memory','Radial','Dual','Complete','Conservative') else 37,24),nn.SiLU(),nn.Linear(24,6))
    nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,f,t,tail,stat):
    z=self.net(f[...,:self.net[0].in_features]).tanh();p,q,r,u,w,g=[v[...,None] for v in z.unbind(-1)]
    h=t.to(f)-1
    fast,mid,slow=[1-torch.exp(-h/k) for k in (4,24,110)]
    lr,lag,spill=[v[...,None] for v in f[...,34:37].unbind(-1)]
    a=p*0*mid;b=a;t2=tail
    k=self.arm
    if k in ("MixBank","Coupling"):k="Complete"
    if k=='A':a=.095*p*slow
    elif k=='B':a=.035*(p*fast+q*mid+r*slow)
    elif k=='C':a=(.055*lr+.065*p)*mid
    elif k=='Delay':a=(.032*p+.075*(.7+.3*q)*(lag+spill)/2)*mid
    elif k=='E':t2=(tail+.47*u.mean((1,2))).clamp(1.001,2.7)
    elif k=='F':
        a=.043*p*mid;b=.015+.045*(1+q)*mid+.035*(1+r)
    elif k=='G':a=(.5+.5*p)*stat.clamp(-.08,.08)
    elif k=='H':
        a=.08*p*mid;t2=(tail+.29*u.mean((1,2))).clamp(1.001,2.7)
    elif k=='I':
        b=(.11+.10*q)*stat.clamp(-.55,.55)
        a=.04*p*mid+b;b=-b
    elif k=='J':
        a=(.03*p+.035*spill)*mid*(1-lr.relu())
        t2=(tail-(.25+.25*u.mean((1,2)))*(.25+spill[:,0,0])).clamp(1.001,2.7)
    elif k in ('LagScan','Memory','Radial','Dual','Complete','Conservative'):
        single,panel,partial,sustain,stable=[v[...,None] for v in f[...,37:42].unbind(-1)]
        link=(.2*single+.8*panel)*(1-.65*stable)
        if k in ('LagScan','Dual','Complete','Conservative'):
            a=a+.145*mid*link*torch.sigmoid(2.2*p)
        if k in ('Memory','Dual','Complete','Conservative'):
            a=a+(.155*sustain*q+.012*stable*r)*slow
        if k in ('Radial','Complete','Conservative'):
            t2=(tail+.27*u.mean((1,2))).clamp(1.001,2.7)
        if k=='Conservative':
            t2=(t2+tail)*.5
            a=a*.5
    elif k in memory[1:]:
        single,panel,partial,sustain,stable=[v[...,None] for v in f[...,37:42].unbind(-1)]
        m,acf2,acf36,acf716,part2,part36,brief,joint=[v[...,None] for v in f[...,46:54].unbind(-1)]
        strength=(2.8*m.abs()+1.4*acf36.abs()).clamp(0,1)
        link=(.2*single+.8*panel)*(1-.65*stable)
        a=.125*mid*link*(.65+.35*p)+.045*g*mid
        if k=='Partial':
            a=a+.46*strength*q*slow
        else:
            w=strength
            if k=='Shrunk':w=w*(.4+.6*(part2.abs()+part36.abs()).clamp(0,1))
            a=a+w*(.46*q*slow+.13*r*(fast-mid))
        t2=(tail+.28*u.mean((1,2))).clamp(1.001,2.7)
    elif k in balance[2:]+("Retrain",):
        single,panel,partial,sustain,stable=[v[...,None] for v in f[...,37:42].unbind(-1)]
        link=(.2*single+.8*panel)*(1-.65*stable)
        a=.122*mid*link*(.70+.30*p)+(.16*sustain*q+.012*stable*r)*slow
        a=a+(.027 if k=="Taper" else .059)*g*mid
        t2=(tail+.28*u.mean((1,2))).clamp(1.001,2.7)
    elif k in dynamic:
        single,panel,partial,sustain,stable=[v[...,None] for v in f[...,37:42].unbind(-1)]
        if k!='Echo':
            link=(.3*single+.7*panel)*(1-.7*stable)
            a=mid*(.115*link*(.7+.3*p)+.018*q*(1-stable))
            t2=(tail-.21*(1+u.mean((1,2)))*(.20+panel[:,0,0])).clamp(1.001,2.7)
        if k!='LinkShape':
            b=(.36*stable+.13*sustain+.016)*r*mid
    else:raise ValueError(k)
    return a,b,t2
def blend(net,f,c):
 if net.arm not in spatial:return c
 w=.32*torch.sigmoid(3*net.net(f[...,:net.net[0].in_features])[...,4].mean(1)-1.5)
 return c+w[:,None,None]*(torch.eye(c.size(-1),device=c.device,dtype=c.dtype)-c)
def radius(t,u):
 return torch.where(u<.1,t[:,None],((1-.1*t.square())/.9).sqrt()[:,None])
def apply(net,feat,mu,tail,p,u):
 f,sd,*st=feat
 a,b,t2=net(f,torch.arange(1,p.size(-1)+1,device=p.device),tail,st[0] if st else None)
 if net.arm in dynamic:
    y=p-mu[:,None]
    v=y+b[:,None]*torch.nn.functional.pad(y[...,:-1],(1,0))
    return mu[:,None]+v*a[:,None].exp()*(radius(t2,u)/radius(tail,u))[...,None,None]
 sign=torch.where((u<.05)|((u>=.1)&(u<.55)),1.,-1.)
 return mu[:,None]+(p-mu[:,None])*(a[:,None]+sign[...,None,None]*b[:,None]).exp()*(radius(t2,u)/radius(tail,u))[...,None,None]
