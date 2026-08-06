import os
import yaml
from pathlib import Path

paths=[
  r"C:/Users/Admin/Downloads/Major_project-main/merged_weapon_dataset_v2/data.yaml",
  r"C:/Users/Admin/Downloads/Major_project-main/merged_weapon_dataset_v2/data_abs.yaml",
]

for p in paths:
  print('\n===',p,'===')
  if not os.path.exists(p):
    print('missing');
    continue
  d=yaml.safe_load(open(p,'r',encoding='utf-8'))
  for k in ['train','val','test']:
    v=d.get(k)
    print(k,'=',v)
    if isinstance(v,str):
      print('  exists:', os.path.exists(v))
      if os.path.exists(v):
        # show a couple files
        pp=Path(v)
        files=list(pp.rglob('*'))[:3]
        print('  sample entries:', [str(f) for f in files])

