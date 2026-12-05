import argparse,json
p=argparse.ArgumentParser();p.add_argument('report');a=p.parse_args();d=json.load(open(a.report))['results'];x={v['scene']:v for v in d['pure_bc']};y={v['scene']:v for v in d['raw']}
assert x.keys()==y.keys() and all(x[k]['initial_hash']==y[k]['initial_hash'] for k in x)
print(dict(episodes=len(x),pure=sum(v['success'] for v in x.values()),raw=sum(v['success'] for v in y.values()),rescues=sum(y[k]['success'] and not x[k]['success'] for k in x),regressions=sum(x[k]['success'] and not y[k]['success'] for k in x)))
