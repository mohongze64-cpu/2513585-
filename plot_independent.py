from pathlib import Path
import csv
from statistics import mean
import matplotlib.pyplot as plt
from PIL import Image

root = Path(__file__).resolve().parent
records = root/'records'/'independent'
figures = root/'figures'
with (records/'metrics.csv').open() as f:
    rows=list(csv.DictReader(f))
methods=['Bicubic','ESRGAN','BSRGAN','Real-ESRGAN']
samples=['brick','grass','gravel','rocket','camera','coins','moon','hubble_deep_field']
labels=['Brick','Grass','Gravel','Rocket','Camera','Coins','Moon','Hubble']
lookup={(r['sample'],r['degradation'],r['method']):r for r in rows}
assert len(lookup)==64
with (records/'summary.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f); writer.writerow(['degradation','method','psnr_mean','ssim_mean','lpips_mean','lpips_wins'])
    for tag in ['bicubic','compound']:
        for method in methods:
            scores=[lookup[s,tag,method] for s in samples]
            wins=sum(float(lookup[s,tag,method]['lpips'])==min(float(lookup[s,tag,m]['lpips']) for m in methods) for s in samples)
            writer.writerow([tag,method,*[round(mean(float(r[k]) for r in scores),6) for k in ['psnr','ssim','lpips']],wins])
fig, axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True,layout='constrained')
for ax,tag,title in zip(axes,['bicubic','compound'],['Bicubic degradation','Compound degradation']):
    for i,s in enumerate(samples):
        a=float(lookup[s,tag,'BSRGAN']['lpips']); b=float(lookup[s,tag,'Real-ESRGAN']['lpips'])
        ax.plot([a,b],[i,i],color='#aab2bd',lw=1.5,zorder=1)
        ax.scatter(a,i,color='#1565a7',s=37,label='BSRGAN' if i==0 else None,zorder=2)
        ax.scatter(b,i,color='#ae482b',marker='D',s=28,label='Real-ESRGAN' if i==0 else None,zorder=2)
    ax.set(title=title,xlabel='LPIPS (lower is better)',xlim=(.04,.57)); ax.grid(axis='x',alpha=.25)
axes[0].set_yticks(range(len(labels)),labels); axes[0].invert_yaxis(); axes[1].legend(fontsize=8,loc='lower right',bbox_to_anchor=(1,-.06))
fig.savefig(figures/'sr-independent-paired.pdf'); plt.close(fig)
fig,axes=plt.subplots(2,5,figsize=(9.4,4.0),layout='constrained')
for i,s in enumerate(['gravel','rocket']):
    for j,m in enumerate(['reference']+methods):
        ax=axes[i,j]; im=Image.open(records/f'{s}_compound'/f'{m}.png'); ax.imshow(im.crop((64,64,192,192)),interpolation='nearest'); ax.axis('off')
        if i==0: ax.set_title('HR reference' if m=='reference' else m,fontsize=10)
        if j==0: ax.text(-.04,.5,s.title(),transform=ax.transAxes,rotation=90,ha='right',va='center',fontsize=10)
fig.savefig(figures/'sr-independent-detail.png',dpi=220); plt.close(fig)


