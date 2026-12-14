"""Collect compact benchmark reports; all solving and reporting is remote."""
import json, subprocess, time
from pathlib import Path
R = Path(__file__).resolve().parent
REMOTE = '/home/wendt/Projects/anchor_recurrent_ppo300_20261207'
while True:
    try:
        result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','bisor',
            'cat '+REMOTE+'/suite/status.json'],capture_output=True,text=True,timeout=25)
        if result.returncode==0:
            status=json.loads(result.stdout)
            (R/'remote_status.json').write_text(json.dumps(status,indent=2))
            if status['status'] in ['complete','failed']:
                names=['manifest.json','status.json','training.json']
                if status['status']=='complete':
                    names += ['validation.json','selection.json','test_results.json','summary.json',
                              'comparison.png','convergence.png','convergence.json']
                dest=R/'results'
                dest.mkdir(exist_ok=True)
                for name in names:
                    subprocess.run(['scp','-q','bisor:'+REMOTE+'/suite/'+name,str(dest/name)],check=True,timeout=60)
                (R/'collection_status.json').write_text(json.dumps(dict(status='collected',
                    remote_status=status['status'],collected_unix=time.time()),indent=2))
                break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        (R/'collection_status.json').write_text(json.dumps(dict(status='retrying',error=str(error),time=time.time())))
    time.sleep(60)
