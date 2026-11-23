import numpy as np
from representation import encode_depth,align_prediction
rng=np.random.default_rng(42);d=rng.uniform(1,50,(9,32,48)).astype(np.float32);m=rng.random(d.shape)>.1;d[~m]=np.nan
for rep in ['inverse','log']:
 q=encode_depth(d,m,rep);assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1 and (q[~m]==0).all()
 const=np.ones_like(d)*4;assert np.isfinite(encode_depth(const,m,rep)).all()
 target=1/d[m] if rep=='inverse' else np.log1p(d[m]);lo,hi=np.quantile(target,[.02,.98]);expected=np.clip((target-lo)/max(hi-lo,1e-5),0,1);assert np.allclose(q[m],expected,atol=1e-6)
 gt=np.linspace(1,50,10000).reshape(100,100);score=1/gt if rep=='inverse' else np.log1p(gt);pred,_,_=align_prediction(score*.3+.4,gt,np.ones_like(gt,dtype=bool),rep,80);assert np.max(abs(pred-gt))<1e-8
print('PASSED: exact target normalization, invalid mask, constant depth, both alignment roundtrips')
