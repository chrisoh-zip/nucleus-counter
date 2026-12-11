"""Official BBBC039 download, validation-only tuning, and held-out evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from nuclei import names, run, decode_annotation, compare, views
import cv2


def download(data):
    data.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for kind in ('images', 'masks', 'metadata'):
        archive = data/f'{kind}.zip'
        if not archive.exists():
            partial = archive.with_suffix('.part')
            urllib.request.urlretrieve(f'https://data.broadinstitute.org/bbbc/BBBC039/{kind}.zip', partial)
            partial.replace(archive)
        checksums[archive.name] = hashlib.sha256(archive.read_bytes()).hexdigest()
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (data/member.filename).resolve()
                if not target.is_relative_to(data.resolve()):
                    raise ValueError('Unsafe archive path')
                if not member.filename.startswith('__MACOSX/'):
                    z.extract(member, data)
    (data/'sha256.json').write_text(json.dumps(checksums, indent=2)+'\n')


def evaluate(data, split, config):
    rows = []
    for stem in names(data, split):
        result = run(data/'images'/f'{stem}.tif', **config)
        truth = decode_annotation(data/'masks'/f'{stem}.png')
        rows.append(dict(image=stem, mean_raw=float(result['raw'].mean()), **compare(result['labels'], truth)))
    return rows


def summary(rows):
    fields = ('pixel_iou','instance_f1','panoptic_quality','absolute_count_error','count_error','merge_candidates','split_candidates')
    return dict(images=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in fields},
                total_predicted=sum(r['predicted'] for r in rows), total_annotated=sum(r['annotated'] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['download','tune','evaluate'])
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('outputs'))
    args = p.parse_args()
    if args.command == 'download':
        download(args.data)
        return
    splits = {s: set(names(args.data,s)) for s in ('training','validation','test')}
    assert [len(splits[s]) for s in splits] == [100,50,50]
    assert not (splits['training'] & splits['validation'] or splits['training'] & splits['test'] or splits['validation'] & splits['test'])
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'tune':
        trials = []
        for scale in (.8, 1.0, 1.2):
            for prominence in (1.5, 2.5, 3.5):
                config = dict(scale=scale, prominence=prominence)
                stats = summary(evaluate(args.data, 'validation', config))
                trials.append(dict(parameters=config, **stats))
                print(config, stats, flush=True)
        best = max(trials, key=lambda r:r['instance_f1'])
        Path('parameters.json').write_text(json.dumps(best['parameters'],indent=2)+'\n')
        (args.output/'tuning.json').write_text(json.dumps(trials,indent=2)+'\n')
        return
    config = json.loads(Path('parameters.json').read_text())
    report = {'parameters':config, 'splits':{}}
    for split in splits:
        rows = evaluate(args.data, split, config)
        report['splits'][split] = summary(rows)
        with (args.output/f'{split}.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(split, report['splits'][split], flush=True)
        # Reproducible illustrative examples, selected by density and raw brightness.
        examples = {'crowded':max(rows,key=lambda r:r['annotated']),
                    'dim':min(rows,key=lambda r:r['mean_raw']), 'bright':max(rows,key=lambda r:r['mean_raw'])}
        report['splits'][split]['examples'] = examples
        for kind,row in examples.items():
            stem = row['image']
            result = run(args.data/'images'/f'{stem}.tif', **config)
            truth = decode_annotation(args.data/'masks'/f'{stem}.png')
            folder = args.output/f'{split}_{kind}'
            folder.mkdir(exist_ok=True)
            for i,frame in enumerate(views(result,truth,stem),1):
                assert cv2.imwrite(str(folder/f'stage_{i}.png'),frame)
    (args.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
