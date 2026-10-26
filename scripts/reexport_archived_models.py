"""Regenerate portable JSON only from the SHA-bound author model archives.

Install requirements-training.lock.txt first. This script reads companion
identity records before loading the archived joblib, and never refits a model.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json

from openfaith_release.export import export_ensemble


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets-dir',type=Path,default=Path(__file__).resolve().parents[1]/'models')
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('choose a new output directory')
    generated=[]
    for name in ('submission_k2','strict_k2'):
        identity=json.loads((args.assets_dir/'original'/f'{name}.json').read_text())
        path=args.assets_dir/'original'/f'{name}.joblib'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=identity['source_sha256']:
            raise ValueError('archived model hash mismatch')
        for key,distribution in [('numpy','numpy'),('scipy','scipy'),('sklearn','scikit-learn'),('joblib','joblib')]:
            if importlib.metadata.version(distribution)!=identity['runtime'][key]:
                raise ValueError('archived estimator environment mismatch: '+key)
        import joblib
        models=joblib.load(path)
        reference_path=args.assets_dir/f'{name}.json'
        reference=json.loads(reference_path.read_text())
        result=export_ensemble(models,reference['protocol'],reference['metadata'])
        text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
        reference_bytes=reference_path.read_bytes()
        payload=text.encode('utf-8')
        if b'\r\n' in reference_bytes:
            payload=payload.replace(b'\n',b'\r\n')
        if hashlib.sha256(payload).hexdigest()!=hashlib.sha256(reference_bytes).hexdigest():
            raise ValueError('re-export differs from the released portable model')
        generated.append((name,payload))
    args.output_dir.mkdir(parents=True)
    for name,payload in generated:
        (args.output_dir/f'{name}.json').write_bytes(payload)
    print(json.dumps({'status':'PASS_BYTE_IDENTICAL_REEXPORT','models':len(generated)}))


if __name__=='__main__':
    main()
