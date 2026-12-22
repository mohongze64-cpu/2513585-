from pathlib import Path
import csv, statistics as st
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parent
records=root/'records'
src=root
fig=src/'figures'
methods=['Bicubic','ESRGAN','BSRGAN','Real-ESRGAN']
rows=list(csv.DictReader((records/'blur_sweep'/'metrics.csv').open()))
fig1,axes=plt.subplots(1,3,figsize=(10,3.1),sharey=True,layout='constrained')
for ax,sample,title in zip(axes,['text','lines','texture'],['Text','Regular lines','Coffee']):
 for method in methods:
  y=[st.mean(float(x['lpips']) for x in rows if x['sample']==sample and x['method']==method and int(x['radius'])==r) for r in range(4)]
  ax.plot(range(4),y,marker='o',label=method)
 ax.set(title=title,xlabel='Blur radius (px)',xticks=range(4)); ax.grid(alpha=.25)
axes[0].set_ylabel('LPIPS (lower is better)'); axes[-1].legend(fontsize=7,loc='best'); fig1.savefig(fig/'sr-blur-by-content.pdf'); plt.close(fig1)
fig2,axes=plt.subplots(2,5,figsize=(10,1.45),layout='constrained')
for i,box in enumerate([(84,33,179,51),(130,142,245,164)]):
 for j,method in enumerate(['reference']+methods):
  im=Image.open(records/'text_compound'/(method+'.png')).crop(box)
  axes[i,j].imshow(im,interpolation='nearest'); axes[i,j].axis('off')
  if i==0: axes[i,j].set_title('HR reference' if j==0 else method,fontsize=9)
fig2.savefig(fig/'sr-text-detail.png',dpi=240); plt.close(fig2)


