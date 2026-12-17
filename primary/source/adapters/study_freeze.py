"""Fail closed on altered code, protocol, models, calibration or episode panels."""
import hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'))

def verify(spec,root):
    root=Path(root)
    from scripts.primary_stage import ready
    manifest=json.loads((root/'experiment_manifest.json').read_text())
    progress=json.loads((root/'protocol/progress.json').read_text())
    lock=json.loads((root/'protocol/source_lock.json').read_text())
    errors=ready(spec['stage'],manifest,progress,lock)
    freeze_path=root/'protocol/freeze.json'
    if not freeze_path.exists() or spec.get('freeze_sha256')!=sha(freeze_path):errors.append('Missing or mismatched run freeze digest')
    tree=json.loads((root/'protocol/source_tree.json').read_text())
    for name,digest in tree['files'].items():
        if not (root/name).is_file() or sha(root/name)!=digest:errors.append('Changed source: '+name)
    panel=json.loads((root/'protocol/test_manifest.json').read_text())
    allowed={canonical(unit) for unit in panel['units']}
    for case in spec['cases']:
        unit={'stage':spec['stage'],'method':spec['method'],'policy_seed':spec.get('policy_seed',0),'case':case}
        if canonical(unit) not in allowed:errors.append('Unregistered episode: '+case['episode_id'])
    models=json.loads((root/'protocol/model_manifest.json').read_text())
    if sha(spec['fusion_calibration'])!=models['fusion_calibration_sha256']:errors.append('Fusion calibration changed')
    if spec['method'] in models['method_variants']:
        name=models['method_variants'][spec['method']]+'_'+str(spec['policy_seed'])+'.pt'
        path=Path(spec['checkpoint_folder'])/name
        if not path.is_file() or sha(path)!=models['checkpoints'][name]:errors.append('Model checkpoint changed: '+name)
    assets=json.loads((root/'protocol/ASSET_MANIFEST_INDEX.json').read_text())['manifests']
    for scene in {case['scene_id'] for case in spec['cases']}:
        path=Path('/evidence/assets/manifests')/(scene+'.json')
        if scene not in assets or not path.is_file() or sha(path)!=assets[scene]['sha256']:errors.append('Scene asset manifest changed: '+scene)
    if errors:raise RuntimeError('Held-out gate rejected: '+str(errors))
    return {'freeze_sha256':spec['freeze_sha256'],'verified_units':len(spec['cases'])}
