from pathlib import Path
import argparse
import json
import numpy as np
from .features import build_features
from .portable import RiskEnsemble, sha256
from .io import load_input,write_json,save_npz
from .metrics import metric_bundle

def _features(data):
    if 'features' in data:
        return np.asarray(data['features'],dtype=np.float64)
    return build_features(data['root_score'],data['root_decision'],data['target_response'],data['control_response'])

def _evaluation_metrics(labels, risk):
    y=np.asarray(labels)
    if y.dtype.kind not in 'biu' or y.shape!=risk.shape or not np.isin(y,[0,1]).all():
        raise ValueError('failure_target must be aligned binary integers')
    if len(np.unique(y))==2:
        return metric_bundle(y,risk), None
    clipped=np.clip(risk,1e-7,1-1e-7)
    constant=float(y[0])
    return {'fail_auroc':None,'fail_auprc':None,
            'brier':float(np.mean((risk-y)**2)),
            'log_loss_nats':float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
            'tie_aware_aurc':constant,'risk_at_80':constant}, 'Ranking discrimination metrics require both classes; predictions remain valid.'

def main(argv=None):
    p=argparse.ArgumentParser(description='OpenFaith portable detector-response risk auditing')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('predict','replay'):
        s=sub.add_parser(name,help='deployment ensemble' if name=='predict' else 'registered held-out-fold replay')
        s.add_argument('--model',required=True,type=Path)
        s.add_argument('--input',required=True,type=Path)
        s.add_argument('--output-dir',required=True,type=Path)
        s.add_argument('--sha256',help='optional independently recorded model hash')
        s.add_argument('--threshold',type=float,default=0.20)
        if name=='replay':
            s.add_argument('--expected-key',default='expected_submission_k2')
            s.add_argument('--tolerance',type=float,default=1e-12)
    s=sub.add_parser('fit-risk',help='fit GBDT/HGB/ExtraTrees heads on registered [5,N,F] panels')
    s.add_argument('--input',type=Path,required=True)
    s.add_argument('--output-dir',type=Path,required=True)
    s.add_argument('--candidate',help='optional single portable candidate; default GBDT/ExtraTrees registry')
    s=sub.add_parser('verify-assets',help='check local artifact hashes from a manifest')
    s.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args(argv)
    if args.command=='verify-assets':
        manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
        root=args.manifest.parent
        for item in manifest['artifacts']:
            path=(root/item['path']).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('manifest path escapes asset root')
            if sha256(path)!=item['sha256']:
                raise ValueError('asset SHA256 mismatch: '+item['path'])
        print(json.dumps({'status':'PASS','artifacts':len(manifest['artifacts'])}))
        return
    if args.output_dir.exists():
        raise FileExistsError('choose a new --output-dir; existing outputs are preserved')
    data=load_input(args.input)
    if args.command=='fit-risk':
        from .fit import fit_risk
        model,q,audits=fit_risk(data,args.candidate)
        args.output_dir.mkdir(parents=True)
        write_json(args.output_dir/'model.json',model)
        save_npz(args.output_dir/'oof_predictions.npz',risk=q,outer_fold=data['outer_fold'])
        write_json(args.output_dir/'audit.json',{'fold_audit':audits,'metrics':metric_bundle(data['failure_target'],q)})
        print(json.dumps({'status':'PASS','rows':len(q),'output_dir':str(args.output_dir)}))
        return
    if not 0<=args.threshold<=1:
        raise ValueError('threshold must be between zero and one')
    model=RiskEnsemble.load(args.model,args.sha256)
    x=_features(data)
    q=model.predict(x) if args.command=='predict' else model.predict_oof(x,data['outer_fold'])
    report={'schema':'openfaith-portable-result-v1','mode':args.command,'protocol':model.protocol,'rows':len(q),
            'model_sha256':sha256(args.model),'threshold':args.threshold,
            'retained':int(np.count_nonzero(q<=args.threshold)),
            'probability_threshold_has_no_finite_sample_risk_guarantee':True}
    if 'failure_target' in data:
        report['metrics'],note=_evaluation_metrics(data['failure_target'],q)
        if note:
            report['metric_notes']=note
    if args.command=='replay' and args.expected_key in data:
        delta=float(np.max(np.abs(q-data[args.expected_key])))
        report['max_abs_reference_error']=delta
        report['reference_tolerance']=args.tolerance
        if delta>args.tolerance:
            raise ValueError('replay exceeds reference tolerance: '+str(delta))
    args.output_dir.mkdir(parents=True)
    save_npz(args.output_dir/'predictions.npz',risk=q,retained=q<=args.threshold)
    write_json(args.output_dir/'report.json',report)
    print(json.dumps(report,sort_keys=True))
