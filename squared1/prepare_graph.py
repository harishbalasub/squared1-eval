"""Create graph observations from current recorded simulator states, atomically."""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
import mimicgen
from .models import graph as G
import robomimic.utils.env_utils as E
import robomimic.utils.obs_utils as O

ROOT = Path(__file__).resolve().parent

def prepare(source, output, limit=None):
    task="square_d1"
    suffix = '_smoke' if limit else ''
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_suffix('.partial.hdf5')
    if tmp.exists():
        raise FileExistsError(tmp)
    O.initialize_obs_utils_with_obs_specs({'obs':{'low_dim':[G.KEY, 'robot0_eef_pos', 'object']}})
    spec = G.graph_spec(task)
    started = time.time()
    max_eef_error = 0.
    max_object_error = 0.
    count = 0
    with h5py.File(source, 'r') as src, h5py.File(tmp, 'w') as dst:
        data = dst.create_group('data')
        for k, v in src['data'].attrs.items():
            data.attrs[k] = v
        meta = json.loads(src['data'].attrs['env_args'])
        env = E.create_env_from_metadata(meta, render=False, render_offscreen=False, use_image_obs=False)
        names = sorted(src['data'], key=lambda x:int(x.split('_')[-1]))
        if limit:
            names = names[:limit]
        for di, name in enumerate(names):
            demo = src['data'][name]
            env.reset_to({'states':demo['states'][0], 'model':demo.attrs['model_file']})
            states = demo['states'][:]
            obs_group = demo['obs']
            eef = obs_group['robot0_eef_pos'][:]
            graphs = np.empty((len(states),len(spec['names'])*G.WIDTH), dtype=np.float32)
            for i, state in enumerate(states):
                env.env.sim.set_state_from_flattened(state)
                env.env.sim.forward()
                graphs[i] = G.extract_graph(env.env, spec)
                error = np.max(np.abs(graphs[i].reshape(-1,G.WIDTH)[spec['eef'],:3]-eef[i]))
                max_eef_error = max(max_eef_error, float(error))
                if i in (0, len(states)//2, len(states)-1):
                    live = env.get_observation()
                    max_object_error = max(max_object_error,float(np.max(np.abs(live['object']-obs_group['object'][i]))))
                    np.testing.assert_allclose(live[G.KEY],graphs[i],atol=1e-6)
            assert max_eef_error < 1e-5, (name,max_eef_error)
            assert max_object_error < 1e-4, (name,max_object_error)
            out = data.create_group(name)
            for k,v in demo.attrs.items(): out.attrs[k]=v
            for k in ('actions','rewards','dones'):
                out.create_dataset(k,data=demo[k][:])
            out.create_group('obs').create_dataset(G.KEY,data=graphs,compression='lzf')
            count += len(states)
            if di%25==0 or di+1==len(names):
                print(task,di+1,'/',len(names),'demos',count,'states','seconds',round(time.time()-started),flush=True)
        data.attrs['total'] = count
        dst.attrs['graph_spec'] = json.dumps(spec)
        dst.attrs['graph_validation'] = json.dumps(dict(max_eef_error=max_eef_error,max_object_error=max_object_error,
                                                       states=count,demonstrations=len(names)))
        if 'mask' in src and not limit:
            src.copy('mask', dst)
    tmp.replace(output)
    print('Prepared',output,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--limit',type=int)
 a=p.parse_args();prepare(a.source,a.output,a.limit)
