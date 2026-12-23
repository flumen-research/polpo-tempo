from pathlib import Path
import os,torch,numpy as np
from polpo_finance import FinanceNano
torch.set_num_threads(1)
root=Path.cwd()
m=FinanceNano(root/'base',root/'Coupling-37.safetensors')
for a,l,h in [(2,32,1),(3,49,21),(8,96,260),(100,260,5)]:
 x=np.random.default_rng(31).normal(size=(2,a,l)).cumsum(2)
 def sample(s):return m.sample(x,num_samples=8,horizon=h,seed=s)
 y=sample(4)
 assert y.shape==(2,8,a,h) and y.isfinite().all() and torch.equal(y,sample(4)) and not torch.equal(y,sample(8))
 print('pass',a,l,h)
if os.getenv('RUN_CUDA')=='yes':
 g=FinanceNano(root/'base',root/'Coupling-37.safetensors','cuda')
 x=np.loadtxt('history.csv',delimiter=',').T
 rng=np.random.default_rng(1);noise=(rng.normal(size=(1,256,3,21)),rng.random((1,256)))
 def run(m):return m.sample(x,mode='price',num_samples=256,noise=noise).cpu()
 a=run(m);b=run(g);print(torch.cuda.get_device_name(),float((a-b).abs().max()),torch.cuda.max_memory_allocated())
 torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-4)
