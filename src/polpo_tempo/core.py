import torch
from torch import nn
from .model import Transition
from .sampling import prefix
from .statistics import summarize
spatial_only=('ShrinkNet','Blend','Loading','Route')
def obs(x):
    s=summarize(x)
    if x.size(-1)<=48:s.inputs[...,15]=0.
    assert s.inputs.isfinite().all()
    return s

def features(s,theta):
    d=s.inputs
    return torch.cat([d,torch.stack((theta.rate.sqrt(),theta.scale.log(),theta.transient,theta.center/(s.variance.sqrt()+.01)),dim=-1)],-1)

def f1(x):
    d=x.double().diff()
    z=(d-d.mean(-1,True))/d.std(-1,correction=0,keepdim=True).clamp_min(1e-8)
    r=(z[...,1:]*z[...,:-1]).mean(-1).quantile(.5,dim=1)
    return (torch.where(r<0,.36,-.4)*((r.abs()-.08)/.18).clamp(0,1)).to(x.dtype)
def info(x,s,th):
    a=x/s.scale
    q=[((a[...,k:]-a[...,:-k]).square().mean(2)/k).clamp_min(1e-5).log() if a.size(-1)>k else torch.zeros_like(th.scale) for k in (5,20,65)]
    return (torch.cat([features(s,th),torch.stack(q,-1).clamp(-6,6)],2),f1(x),s.scale,*th)

class Head(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.enc=nn.Sequential(nn.Linear(37,32),nn.SiLU(),nn.Linear(32,20),nn.SiLU())
        self.out=nn.Linear(40,dict(B=8,D=10,E=12,C=1,T=10)[arm])
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,f):
        a=self.enc(f)
        return self.out(torch.cat([a,a.mean(1,True).expand_as(a)],2))
def observe(x):
    # A top eigenvector is not identified at a tie. Keep the observed correlation there.
    s=obs(x)
    if x.size(1)==1:return s
    h=torch.linalg.eigvalsh(s.correlation)
    tied=(h[:,-1]-h[:,-2])<=1.e-4*h[:,-1]
    return s._replace(factor=torch.where(tied[:,None,None],s.correlation,s.factor))

def collect(x,s,th):
    d=x.diff()/s.scale
    def unit(y):
        return torch.nn.functional.normalize(y-y.mean(-1,True),dim=-1)
    a=unit(d)
    b=unit(x[...,5:]-x[...,:-5])
    c=unit(d[...,-32:])
    # normalized one-sided empirical lag regression, tapered to reduce noise
    m=sum((a[...,k:]@a[...,:-k].mT)*(9-k)/36 for k in range(1,9))
    eye=torch.eye(x.size(1),device=x.device,dtype=x.dtype)
    m=m*(1-eye)
    m=m/m.norm(dim=(1,2),keepdim=True).clamp_min(.28)
    return (*info(x,s,th),s.correlation,s.factor,b@b.mT,c@c.mT,m)
def parameters(data,o,h=260):
    f,w,sd,rate,center,scale,burst,c,tail=data[:-5]
    g=((f[:,:,2].abs()/2+f[:,:,18:20].mean(2).abs()+f[:,:,-2].abs()).mean(1)-.20).div(.6).clamp(0,1)
    v=g[:,None,None]*o.tanh()
    mix=.44*g*torch.sigmoid(5*v[...,4].mean(1)-2.)
    c=c+mix[:,None,None]*(torch.eye(c.size(1),device=c.device,dtype=c.dtype)-c)
    t=torch.arange(h,device=c.device,dtype=c.dtype)
    k=rate*torch.exp(1.9*v[...,3])+.032*v[...,3].clamp_min(0)
    a=torch.exp(-k)
    drift=-torch.expm1(-k)*(center*(1+.55*v[...,5]))
    amp=scale[...,None]*(1+burst[...,None]*(-.05*t).exp())*torch.exp(.66*v[...,0,None]+.53*v[...,1,None]*torch.exp(-t/(25*torch.exp(1.4*v[...,7,None]))))
    b=.76*v[...,6];d=torch.exp(-1/(8*torch.exp(1.5*v[...,9])))
    slow=.55*v[...,8]*(1-d.square()).sqrt()
    gain=(w[:,None]+.39*v[...,2]).clamp(-.49,.68)
    return c,a,drift,amp,b,d,slow,gain,sd,tail

def path(par,z,u,trend=True):
    c,a,drift,amp,b,d,slow,gain,sd,tail=par
    ma=(z[...,1:]+b[:,None,:,None]*z[...,:-1])/(1+b[:,None,:,None].square()).sqrt()
    z=torch.cat((z[...,:1],ma),3)
    z=z+slow[:,None,:,None]*prefix(d,z)
    r=torch.where(u<.1,tail[:,None],((1-.1*tail.square())/.9).sqrt()[:,None])
    shock=z*amp[:,None]*r[...,None,None]
    state=prefix(a,shock+drift[:,None,:,None] if trend else shock)
    return (state+gain[:,None,:,None]*state.diff(prepend=torch.zeros_like(state[...,:1])))*sd[:,None]
def normalize(c):
    v=c.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-12).rsqrt()
    z=c*v[...,None,:]*v[...,:,None]
    I=torch.eye(c.size(-1),device=c.device,dtype=c.dtype)
    return .5*(z+z.mT)*(1-I)+I

def moments(v):
    w=v-v.mean(-1,True)
    return w@w.mT/v.size(-1)

def weighted(v,a):
    weights=torch.as_tensor(a,device=v.device,dtype=v.dtype)**torch.arange(v.size(-1)-1,-1,-1,device=v.device)
    w=weights/weights.sum()
    z=v-(v*w).sum(-1,True)
    return (z*w)@z.mT

def shrink(v,kind):
    x=v-v.mean(-1,True);n=x.size(2);p=x.size(1)
    s=x@x.mT/n
    mu=s.diagonal(dim1=-1,dim2=-2).mean(1)
    alpha=s.square().mean((1,2))
    gap=alpha-mu.square()/p
    if kind=='A5':
        beta=(x.square().sum(1).square().mean(1)/p**2-alpha)/n
    else:beta=(alpha+mu.square())/(n+1)
    w=(beta/gap.clamp_min(1e-18)).clamp(0,1)
    eye=torch.eye(p,device=x.device,dtype=x.dtype)
    return s*(1-w[:,None,None])+(w*mu)[:,None,None]*eye

def statistics(x,s):
    d=x.diff()/s.scale
    c=s.correlation
    I=torch.eye(c.size(-1),device=c.device,dtype=c.dtype)
    w=d-d.mean(-1,True)
    robust=w.clamp(-2.7,2.7)
    z=(w/prefix(torch.full_like(d[...,0],.94),(.06*w.square())[:,None])[:,0].add(.08).sqrt()).clamp(-3.5,3.5)
    s0=normalize(moments(z))
    r=normalize(weighted(w,.96))
    rc=normalize(moments(robust))
    dcc=.55*s0+.45*normalize(weighted(z,.975))
    # the bank is also the basis for adaptive selection
    return torch.stack([c,rc,r,dcc,s0,normalize(shrink(d,'A6')),s.factor,normalize(moments(x[...,5:]-x[...,:-5]))],1)
class Spatial(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.kind=k
        self.temporal=Head('D')
        width=10 if k in ('Scale','ShrinkNet','Smooth') else 24
        final=1 if k=='ShrinkNet' else 9 if k in ('Blend','Route') else 14 if k=='Loading' else 2 if k in ('Scale','Smooth') else 12
        self.enc=nn.Sequential(nn.Linear(57,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.out=nn.Linear(width*2,final)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)
        if k=='Loading':nn.init.normal_(self.out.weight[9:],std=.08)
    def forward(self,f,logit,bank):
        dev=f.device
        emp=bank[:,0]
        I=torch.eye(emp.size(-1),device=dev,dtype=f.dtype)
        contrast=(bank-emp[:,None]).square().mean(3).add(1e-8).sqrt()
        summary=torch.cat((contrast.transpose(1,2),(emp-I).abs().mean(2,True),(bank[:,7]-I).abs().mean(2,True)),2)
        z=self.enc(torch.cat([f,logit.tanh(),summary],2))
        return self.out(torch.cat([z,z.mean(1,True).expand_as(z)],2))

def conditional(net,data,bank,h=260,off=''):
    k=net.kind
    f=data[0]
    logits=net.temporal(f)
    base=parameters(data,logits,h)
    c,a,m,amp,b,d,slow,gain,sd,tail=base
    v=net(f,logits,bank)
    I=torch.eye(c.size(-1),device=c.device,dtype=c.dtype)
    if off=='All':return base
    if k=='ShrinkNet':
        if off!='Cov':
            alpha=torch.sigmoid(v.mean(1)[:,:,None]-2)
            c=(1-alpha)*bank[:,0]+alpha*I
    elif k not in ('Scale','Smooth') and off!='Cov':
        scores=v[...,:9].mean(1)
        bias=scores.new_tensor([2.7,.2,.0,-1.,.0,.1,.0,-.5,-1.])
        weights=torch.softmax(scores+bias,1)
        if off=='Hard':weights=torch.nn.functional.one_hot(weights.argmax(1),9).to(c)
        if k=='Route':weights=weights+(torch.nn.functional.one_hot(weights.argmax(1),9).to(c)-weights).detach()
        basis=torch.cat([c[:,None],bank],1)
        c=(basis*weights[...,None,None]).sum(1)
        if k=='Loading':
            z=v[...,10:].tanh()
            R=bank[:,0]
            z=z+R@z/(1+R.abs().sum(2,True))
            z=z/(.35+z.square().sum(-1,True)).sqrt()
            mix=torch.sigmoid(v[...,9].mean(1)-1.7)[:,None,None]
            c=c+mix*(z@z.mT+torch.diag_embed(1-z.square().sum(-1))-c)
    if off=='Hist':c=.85*bank[:,0]+.15*I
    if off=='Independent':c=I.expand_as(c)
    if k not in spatial_only and off!='Scale':
        val=v.tanh()
        t=torch.arange(h,device=c.device,dtype=c.dtype)
        if k in ('Smooth','Guard'):
            slow=slow+.23*val[...,-1]
            amp=amp*(.26*val[...,-2,None]).exp()
        else:
            r=val[...,-2,None]*.34
            shift=val[...,-1,None]*.53
            amp=amp*torch.exp(r+shift*(-torch.expm1(-t/48)))
            if k!='Scale' and off!='Slow':
                slow=slow+.17*val[...,-3]
    if k not in ("Scale","Smooth") or off in ("Hist","Independent"):c=.998*c+.002*I
    return (c,a,m,amp,b,d,slow,gain,sd,tail)
challenge=('Hybrid', 'Reset', 'Scratch')
post=('PostScale', 'SmoothScale', 'Focus', 'Local')
def descriptors(x,s):
    d=x.diff()/s.scale
    z=d-d.mean(-1,True)
    def clip(q):return q.clamp(.08,5.)
    def rms(q):return clip(q.square().mean(-1).sqrt())
    def ew(q,k):
        w=q.new_tensor(k)**torch.arange(q.shape[-1]-1,-1,-1,device=q.device)
        return clip((q.square()@(w/w.sum())).sqrt())
    short,mid,long=[ew(z,a) for a in (.83,.94,.988)]
    roll=rms(z[...,-21:])
    mad=clip(1.4826*(z-z.median(-1,True).values).abs().median(-1).values)
    robust=clip(rms(z.clamp(-2.5,2.5))*1.011)
    # GARCH(1,1) forecast initialized at one. alpha=.07 beta=.90.
    w=.9**torch.arange(z.size(-1)-1,-1,-1,device=z.device,dtype=z.dtype)
    gj=(1+.07*((z.square()-1)@w)).clamp_min(.01).sqrt()
    # conditional change-scale adjustments, all dimensionless
    vv=z.square().clamp_max(16).std(-1)
    msv=.2*short+.5*mid+.3*long
    filt=rms(z[...,1:]-(s.inputs[...,2:3]/4).clamp(-.6,.6)*z[...,:-1])
    reg=torch.sigmoid(5*(short-long))
    a=torch.stack([roll,mid,msv,mad,robust,gj,.5*(mid+1),
        mid*(.88+.08*vv),((21*roll.square()+30)/51).sqrt(),
        .55*mid+.45*mid.mean(1,True),.35*short+.65*long,
        reg*short+(1-reg)*long,filt,.5*(short+long)],-1)
    prev=rms(z[...,max(-96,-z.shape[-1]):-21])
    last=z[...,-1]
    b=torch.stack([short,mid,long,vv,prev,reg,last,last.abs(),rms(z.clamp_max(0)),rms(z.clamp_min(0))],-1)
    return torch.cat([clip(a).log(),b.clamp(-6,6)],-1)
class Scale(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.kind=k
        self.parent=Spatial('ShrinkNet') if k not in post else Spatial('ShrinkNet').temporal
        h=10 if k=='Light' else 24 if k not in challenge else 32
        self.enc=nn.Sequential(nn.Linear(61,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.out=nn.Linear(2*h,17 if k=='Mix' else 9 if k in challenge else 5)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,f,v):
        a=self.enc(torch.cat([f,v],-1))
        return self.out(torch.cat([a,a.mean(1,True).expand_as(a)],-1))

def law08(net,data,bank,v,h=260,off=''):
    k=net.kind
    p=parameters(data,net.parent(data[0]),h) if k in post else conditional(net.parent,data,bank,h)
    if off=='Parent':return p
    c,a,m,amp,b,d,slow,gain,sd,tail=p
    raw=net(data[0],v)
    z=raw.tanh()
    t=torch.arange(h,device=c.device,dtype=c.dtype)
    short=.32*z[...,0]
    long=.42*z[...,1]
    decay=30*torch.exp(1.8*z[...,2])
    transient=torch.exp(-t/decay[...,None])
    if k=='Mix':
        long=(raw[...,3:].softmax(2)*v[...,:14]).sum(2)*.65+long*.6
    else:
        short=short+.11*z[...,3].mean(1,True)
        long=long+.13*z[...,4].mean(1,True)
    factor=short[...,None]*transient+long[...,None]*(1-transient)
    if k in ('Guarded','Tempered'):factor=.55*factor
    if k=='SmoothScale':factor=factor*.7
    if k in ('Focus','Local'):
        # Low volatility persistence is informative only in weakly serial increments.
        # Never depend on units or labels. Keep a nonzero residual at high signal.
        temporal=(data[0][...,2:6].abs().mean(2)).mean(1,True)
        support=.10+.90*torch.sigmoid(9*(.58-temporal))
        if k=='Local':support=support*torch.sigmoid(3*(1.1-v[...,3].mean(1,True)/4))
        factor=factor*support[...,None]
    if k in ('Hybrid','Scratch','Reset'):
        # Mean target carried by the original drift. Learned attenuation changes reversion.
        if off!='Rate':
            rate=a.clamp_min(1e-8).log()*torch.exp(.65*z[...,5])
            a=rate.exp()
        # Common uncertainty class, expected squared radius one
        if off!='Tail':tail=(tail+.42*z[...,6].mean(1)).clamp(1.01,2.9)
        if off!='Cov':
            q=.4*raw[...,7].mean(1).sub(2).sigmoid()[:,None,None]
            c=c+q*(bank[:,1]-c)
        factor=factor+.16*z[...,8,None]*v[...,5,None].clamp(-1,1)
    if k=='Tail' and off!='Tail':
        tail=(tail+.32*z[...,4].mean(1)).clamp(1.01,2.9)
    if off!='Scale':amp=amp*factor.exp()
    return c,a,m,amp,b,d,slow,gain,sd,tail
