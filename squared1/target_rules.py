import numpy as np
def geometry(graph):
 g=np.asarray(graph).reshape(16,14);return g[12,:3],g[14,:3],g[15,:3]
def predicates(graph,z0):
 e,n,p=geometry(graph);lift=float(n[2]-z0)
 return [bool(np.linalg.norm(e-n)<.08),lift>.015,lift>.04,bool(lift>.03 and np.linalg.norm(n[:2]-p[:2])<.03)]
