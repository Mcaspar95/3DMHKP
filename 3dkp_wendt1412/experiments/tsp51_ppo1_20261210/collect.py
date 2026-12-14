import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent;REMOTE='/home/wendt/Projects/tsp51_ppo1_20261210'
while True:
    try:
        probe=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','bisor','cat '+REMOTE+'/final_status.json'],capture_output=True,text=True,timeout=20)
        if probe.returncode==0:
            status=json.loads(probe.stdout);names=['final_status.json','preflight.json','launch.json','manifest.json','pilot.json','prior.json','optimum.json']
            if status['status']=='complete':
                names+=['comparison.json','learning.png','temperatures.png']
                for arm in ['prior','scratch']:
                    names += [arm+'/'+name for name in ['training.json','validation.json','selection.json','test_results.json','calibration/fit.json']]
            else:names+=['coordinator.log','status.json']
            for name in names:
                dest=R/'results'/name;dest.parent.mkdir(parents=True,exist_ok=True)
                subprocess.run(['scp','-q','bisor:'+REMOTE+'/'+name,str(dest)],check=True,timeout=60)
            (R/'collection_status.json').write_text(json.dumps(dict(status='collected',result=status),indent=2));break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        (R/'collection_status.json').write_text(json.dumps(dict(status='retrying',error=str(error))))
    time.sleep(20)
