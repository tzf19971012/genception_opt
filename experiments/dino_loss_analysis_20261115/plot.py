from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
rows=json.loads((P/'rows.json').read_text())
colors={'hypersim':'#1982c4','tartanair+vkitti':'#ff924c','re10k':'#8ac926'}
fig,axes=plt.subplots(2,2,figsize=(13,7.5))
for row,arm in enumerate(['three','four']):
 data=[x for x in rows if x['arm']==arm]
 for domain in sorted({x['domain'] for x in data}):
  for batch,marker in [(56,'x'),(4,'o')]:
   group=[x for x in data if x['domain']==domain and x['microbatch']==batch]
   for col,key in enumerate(['loss','grad_norm']):
    axes[row,col].scatter([x['step'] for x in group],[x[key] for x in group],s=22,c=colors.get(domain,'gray'),marker=marker,label=domain+' bs'+str(batch))
 for col,key in enumerate(['loss','grad_norm']):
  ax=axes[row,col];ax.axvline(1907 if arm=='three' else 1534,color='gray',ls='--',lw=1,label='batch56 to4')
  ax.set(xlabel='Optimizer step',ylabel=key,title=('Three datasets' if arm=='three' else 'Four datasets (+RE10K)')+' / '+key)
  ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.suptitle('DVD+DINO: logged loss by batch domain (sparse historical logging)',fontsize=13)
fig.tight_layout();fig.savefig(P/'loss_by_domain.png',dpi=150);fig.savefig(P/'loss_by_domain.svg')
