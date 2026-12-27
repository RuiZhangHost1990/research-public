"""Read-only environment probe; run with main, report or gpu."""
import sys,platform,json
from importlib import metadata
profiles={
 'main':{'numpy':'1.24.3','pandas':'2.0.3','scipy':'1.10.1','scikit-learn':'1.3.2','torch':'2.4.0','joblib':'1.4.2','threadpoolctl':'3.5.0'},
 'report':{'numpy':'1.26.4','pandas':'2.2.3','scipy':'1.11.4','scikit-learn':'1.6.1','matplotlib':'3.8.0','threadpoolctl':'3.6.0'},
 'gpu':{'torch':'2.2.0','numpy':'1.26.4'}}
name=sys.argv[1];req=profiles[name];actual={};errors=[]
for pkg,v in req.items():
 try:actual[pkg]=metadata.version(pkg)
 except metadata.PackageNotFoundError:actual[pkg]='MISSING'
 if actual[pkg].split('+')[0]!=v:errors.append(pkg+' expected '+v)
if name=='main' and sys.version_info[:3]!=(3,8,19):errors.append('Python expected 3.8.19')
if name=='report' and sys.version_info[:2]!=(3,11):errors.append('Python expected 3.11')
result={'profile':name,'python':sys.version,'platform':platform.platform(),'versions':actual}
if name in ('main','gpu'):
 import torch
 result['torch_cuda_build']=torch.version.cuda;result['cuda_available']=torch.cuda.is_available()
 if name=='gpu' and not torch.cuda.is_available():errors.append('CUDA unavailable')
result['errors']=errors;print(json.dumps(result,ensure_ascii=False,indent=2));sys.exit(bool(errors))
