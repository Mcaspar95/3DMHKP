import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent
REMOTE='/home/wendt/Projects/anchor_ppo10_1024_20261210'
while True:
    try:
        probe=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','bisor','cat '+REMOTE+'/final_status.json'],capture_output=True,text=True,timeout=20)
        if probe.returncode==0:
            status=json.loads(probe.stdout)
            names=['final_status.json','preflight.json','launch.json']
            if status['status']=='complete':
                names+=['comparison.json','policy_schedules.json','policy_schedules.png']
                for arm in ['prior','scratch']:
                    names += [arm+'/suite/'+name for name in ['manifest.json','status.json','training.json','validation.json','selection.json','final_modes.json','test_results.json','summary.json','comparison.png','convergence.png','convergence.json']]
            for name in names:
                dest=R/'results'/name;dest.parent.mkdir(parents=True,exist_ok=True)
                subprocess.run(['scp','-q','bisor:'+REMOTE+'/'+name,str(dest)],check=True,timeout=60)
            (R/'collection_status.json').write_text(json.dumps(dict(status='collected',result=status),indent=2))
            break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        (R/'collection_status.json').write_text(json.dumps(dict(status='retrying',error=str(error))))
    time.sleep(20)
