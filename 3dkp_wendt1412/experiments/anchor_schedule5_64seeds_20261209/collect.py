import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent
REMOTE='/home/wendt/Projects/anchor_schedule5_64seeds_20261209'
while True:
    try:
        result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','bisor',
            'cat '+REMOTE+'/final_status.json'],capture_output=True,text=True,timeout=20)
        if result.returncode==0:
            status=json.loads(result.stdout)
            dest=R/'results';dest.mkdir(exist_ok=True)
            files=['final_status.json']
            if status['status']=='complete':
                files+=['fresh64.json','pooled80.json','audit_summary.json','suite/manifest.json',
                    'suite/profits.json','suite/ranking.png','suite/summary.json','suite/status.json']
            for name in files:
                subprocess.run(['scp','-q','bisor:'+REMOTE+'/'+name,str(dest/Path(name).name)],check=True,timeout=60)
            (R/'collection_status.json').write_text(json.dumps(dict(status='collected',result=status),indent=2))
            break
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        (R/'collection_status.json').write_text(json.dumps(dict(status='retrying',error=str(error))))
    time.sleep(20)
