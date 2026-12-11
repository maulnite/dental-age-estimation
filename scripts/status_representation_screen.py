"""Read-only queue and current epoch status."""
import json
from pathlib import Path
import pandas as pd

p=Path('runs/representation-screen-v1')
state=json.loads((p/'status.json').read_text())
print(json.dumps({k:state.get(k) for k in ['status','active_job','started_at','updated_at','controller_pid','error']},indent=2))
for variant,entry in state['jobs'].items():
    history=Path(entry.get('directory',str(p/'jobs'/variant)))/'history.csv'
    progress=pd.read_csv(history).iloc[-1].to_dict() if history.exists() else None
    print(json.dumps({'variant':variant,'status':entry['status'],'progress':progress,'result':entry.get('result')},indent=2))
