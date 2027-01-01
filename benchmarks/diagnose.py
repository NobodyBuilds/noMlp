"""Replay Medium B16 to separate Adam arithmetic from differences in its input gradients."""
import numpy as np
from models import Native, dataset, reference, LR, EPS


def replay():
    shape=[784,512,256,10]
    data=dataset(shape,16,False)
    truth=reference(data)
    model=Native('native',shape,16)
    try:
        model.load(data)
        model.zero()
        model.forward()
        model.backward()
        _,grads=model.gradients()
        model.step()
        updated=model.parameters()
        fields={}
        own_max=0.
        for j,(after,before,g,ref) in enumerate(zip(updated,data[0],grads,truth['grad'])):
            g=g.astype('d')
            expected=-LR*ref/(np.abs(ref)+EPS)
            own=-LR*g/(np.abs(g)+EPS)
            actual=after.astype('d')-before
            error=np.abs(actual-expected)
            own_max=max(own_max,float(np.abs(actual-own).max()))
            if error.max()>fields.get('reference_error',-1):
                k=np.unravel_index(error.argmax(),error.shape)
                fields=dict(layer=j//2+1,kind='bias' if j%2 else 'weight',
                    index=list(map(int,k)),gradient=float(g[k]),reference_gradient=float(ref[k]),
                    update=float(actual[k]),reference_update=float(expected[k]),
                    from_own_gradient=float(own[k]),reference_error=float(error[k]))
        return dict(fields,max_own_error=own_max)
    finally:
        model.close()
