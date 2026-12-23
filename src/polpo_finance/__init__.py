"""POLPO-Tempo Finance Nano. Local inference from verified safetensors."""
from pathlib import Path
import hashlib,torch
from safetensors.torch import load
from polpo_tempo import PolpoNano,core
from .residual import blend,Correct,apply,center,design
from .identity import HASH
class FinanceNano:
    def __init__(self,hybrid,weights,device='cpu'):
        for file in (Path(hybrid)/"config.json", Path(hybrid)/"model.safetensors", Path(weights)):
            if not file.is_file():
                raise FileNotFoundError(f"Missing pretrained Finance Nano file {file}. Download both checkpoints and base/config.json from the versioned model repository.")
        self.model=PolpoNano.from_pretrained(hybrid,device=device)
        buf=Path(weights).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=HASH:raise ValueError('Invalid correction identity')
        self.head=Correct('Coupling')
        self.head.load_state_dict(load(buf),strict=True)
        self.head=self.head.eval().requires_grad_(False).to(device)
        self.device=device
    @torch.inference_mode()
    def sample(self,history,*,horizon=21,num_samples=1000,seed=42,mode='signed',noise=None):
        x=torch.as_tensor(history,dtype=torch.float32,device=self.device)
        if x.ndim==2:x=x[None]
        if x.ndim!=3 or x.size(0)<1 or not 2<=x.size(1)<=100 or x.size(2)<32 or not x.isfinite().all():raise ValueError('history')
        if mode not in ('signed','price') or (mode=='price' and x.min()<=0):raise ValueError('units')
        if type(horizon)!=int or type(num_samples)!=int or not 1<=horizon<=260 or num_samples<1:raise ValueError('shape')
        origin=x[:,None,:,-1:]
        if mode=='price':x=torch.log(100*x/x[...,:1])
        if not x.isfinite().all() or x.abs().max()>1e15:raise ValueError('units')
        sh=(len(x),num_samples,x.size(1),horizon)
        if noise is None:
            gen=torch.Generator(device=self.device).manual_seed(seed)
            e=torch.randn(*sh,generator=gen,device=self.device)
            u=torch.rand(*sh[:2],generator=gen,device=self.device)
        else:e,u=[torch.as_tensor(t,dtype=x.dtype,device=x.device) for t in noise]
        if e.shape!=sh or u.shape!=sh[:2] or not e.isfinite().all() or not ((u>=0)&(u<1)).all():raise ValueError('noise')
        s=core.observe(x);f=core.collect(x,s,self.model.base(s))
        par=core.law08(self.model.head,f,core.statistics(x,s),core.descriptors(x,s),horizon)
        feat=design(x)
        par=(blend(self.head,feat[0],par[0]),*par[1:])
        p=core.path(par,torch.linalg.cholesky(par[0])[:,None]@e,u)
        p=apply(self.head,feat,center(par),par[-1],p,u)
        result=origin+p if mode=='signed' else origin*torch.exp(4*torch.tanh(p/4))
        if not result.isfinite().all() or (mode=='price' and result.min()<=0):raise FloatingPointError('nonfinite output')
        return result


def from_hub(device="cpu"):
    """Fetch the release data only. The local loader verifies tensor identities."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(
        repo_id="flumen-research/POLPO-Tempo-Finance-Nano",
        revision="v0.1.0",
        allow_patterns=["base/config.json", "base/model.safetensors", "Coupling-37.safetensors"],
    ))
    return FinanceNano(root / "base", root / "Coupling-37.safetensors", device=device)
