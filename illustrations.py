"""Rebuild scenario figures from the repository root with Matplotlib."""
import matplotlib.pyplot as plt
import numpy as np
from example import forecast
from pathlib import Path
root=Path(__file__).resolve().parent/'assets'
navy,teal,red='#142e48','#007f78','#c24d25'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac8cf','axes.labelcolor':navy,'text.color':navy,'font.size':10,'axes.titleweight':'bold','axes.titlelocation':'left'})
def diagram(gen):
 fig,ax=plt.subplots(figsize=(12,2.15));ax.axis('off');fig.patch.set_facecolor(navy)
 ax.text(.01,.87,'POLPO   /   '+('GEN     +     R03' if gen else 'TEMPO     +     FINANCE NANO'),color='#7ee1ce',weight='bold',fontsize=12)
 labels=(['Root seed + block','16 process families','64 histories','Joint branches'],['Integer keys','120 burn-in steps','8 variables each','7 retained leads']) if gen else (['Observed levels','Hybrid-37','Coupling-37','Joint scenarios'],['2–100 assets','12,686 parameters','1,278 parameters','Up to 260 steps'])
 for i,(title,sub) in enumerate(zip(*labels)):
  ax.text(.01+.26*i,.47,title,fontsize=14,color='white',weight='bold')
  ax.text(.01+.26*i,.20,sub,color='#c7dae9',fontsize=11)
  if i<3:ax.text(.222+.26*i,.41,'→',color='#7ee1ce',fontsize=18)
 fig.subplots_adjust(left=.03,right=.98,top=.92,bottom=.03)
 fig.savefig(root/'architecture.png',dpi=160);plt.close()
if __name__=='__main__':
 diagram(False)
 x,p,w=forecast();t=np.arange(1,22);fig,axs=plt.subplots(2,3,figsize=(13,6.4),layout='constrained')
 a,b,c,d,e,f=axs.flat
 a.plot(np.arange(-29,1),x[0,-30:],color=navy);a.plot(t,p[:12,0].T,color=teal,alpha=.44,lw=1);a.axvline(0,ls=':',color=red)
 a.set_title('A   History and 12 paths');a.set_ylabel('Asset 1 price')
 for q in [.025,.1,.25]:b.fill_between(t,*np.quantile(p[:,0],[q,1-q],axis=0),color=teal,alpha=.24)
 b.plot(t,np.median(p[:,0],0),color=navy);b.set_title('B   Median and 50 / 80 / 95% bands')
 c.plot(t,(100*(p[0]/x[:,-1:]-1)).T);c.set_title('C   Three assets in draw 1');c.set_ylabel('Change (%)')
 d.imshow(np.corrcoef(p[:,:,-1].T),cmap='Blues',vmin=-1,vmax=1)
 for (i,j),v in np.ndenumerate(np.corrcoef(p[:,:,-1].T)):d.text(j,i,f'{v:.2f}',color='white' if v>.25 else navy,ha='center',va='center')
 d.set_xticks(range(3),['1','2','3']);d.set_yticks(range(3),['1','2','3']);d.set_title('D   Terminal correlation')
 e.hist(w[:,-1]/1000,bins=36,color=teal);e.axvline(95,color=red);e.set_title('E   Terminal wealth (thousands)');e.set_ylabel('Draw count')
 f.step(t,100*(np.minimum.accumulate(w,1)<95000).mean(0),where='post',color=red);f.set_title('F   Ever below 95,000 (%)')
 for ax in [a,b,c,f]:ax.set_xlabel('Steps from origin')
 fig.savefig(root/'scenarios.png',dpi=155)
