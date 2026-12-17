"""Fresh Habitat process per physical episode; persistent inference workers.

The post-test migration amendment documents why renderer state is not reused.
This changes process lifetime only, not the frozen episode implementation.
"""
import json,subprocess,sys
from pathlib import Path

def execute(kind,output,kwargs):
    output=Path(output)
    request=output.parent/(output.name+'.process_request.json')
    result=output.parent/(output.name+'.process_result.json')
    if request.exists() or result.exists():raise RuntimeError('Existing episode process record')
    request.write_text(json.dumps({'kind':kind,'output':str(output),'kwargs':kwargs},indent=2))
    with (output.parent/(output.name+'.process.log')).open('w') as log:
        process=subprocess.run([sys.executable,'-m','adapters.isolated_episode',str(request),str(result)],
            cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,timeout=600)
    if process.returncode or not result.is_file():
        raise RuntimeError('Isolated episode failed, exit '+str(process.returncode)+'; see '+output.name+'.process.log')
    return json.loads(result.read_text())

def main(request,result):
    import cv2
    cv2.setNumThreads(2)
    data=json.loads(Path(request).read_text());kw=data['kwargs']
    if data['kind']=='study':
        from .study_rollouts import episode
        kw['qwen_queue']=Path(kw['qwen_queue'])
        kw['policy_queue']=Path(kw['policy_queue']) if kw['policy_queue'] else None
        row=episode(data['output'],**kw)
    elif data['kind']=='mechanism':
        from .mechanism_rollouts import episode
        kw['queue']=Path(kw['queue'])
        row=episode(data['output'],**kw)
    else:raise ValueError('Unknown episode process kind')
    Path(result).write_text(json.dumps(row,indent=2))

if __name__=='__main__':main(*sys.argv[1:])
