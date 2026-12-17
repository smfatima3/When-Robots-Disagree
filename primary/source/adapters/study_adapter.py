"""Dispatcher for genuinely implemented stages. Missing stages fail explicitly."""
REAL_SIMULATOR_ADAPTER=True
def run(*,stage,manifest,source_lock,output_dir):
    if stage=='E00':
        from .e00_validation import run as validate
        report=validate(output_dir)
        if not report['measurement_passed']:raise RuntimeError('E00 physical measurement validation failed; inspect actual report')
        return {'status':'completed','artifacts':['stage_report.json','measurement_contract.json','prespecified_cases.json']}
    if stage in ['E03','E04','E05']:
        import collections,hashlib,json
        from pathlib import Path
        from .study_rollouts import run as rollouts
        from .mechanism_study import run as mechanism
        root=Path(__file__).resolve().parents[1];out=Path(output_dir)
        panel=json.loads((root/'protocol/test_manifest.json').read_text());models=json.loads((root/'protocol/model_manifest.json').read_text())
        groups=collections.defaultdict(list)
        for unit in panel['units']:
            if unit['stage']==stage:groups[(unit['method'],unit['policy_seed'])].append(unit['case'])
        artifacts=[]
        for (method,seed),cases in groups.items():
            name=method+'_'+str(seed);spec={'stage':stage,'method':method,'policy_seed':seed,'cases':cases,
              'freeze_sha256':hashlib.sha256((root/'protocol/freeze.json').read_bytes()).hexdigest(),
              'fusion_calibration':models['fusion_calibration_remote'],'checkpoint_folder':models['run_dir']+'/models'}
            path=out/(name+'.json');path.write_text(json.dumps(spec,indent=2))
            result=(mechanism if method=='MECHANISM' else rollouts)(out/name,path)
            if result['execution_status']!='COMPLETE':raise RuntimeError('Incomplete physical executions in '+name)
            artifacts.extend([name+'/ledger.json',name+'/episodes.jsonl'])
        return {'status':'completed','artifacts':artifacts}
    raise NotImplementedError(stage+' full protocol adapter has not been completed')
