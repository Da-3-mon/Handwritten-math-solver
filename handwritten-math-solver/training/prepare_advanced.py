"""Build full-expression detection data without altering the original datasets."""
import argparse
import collections
import hashlib
import json
import os
import tempfile
from pathlib import Path

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {
    r'\left(': '(', r'\right)': ')', r'\left|': '|', r'\right|': '|',
    r'\lim_': 'lim', r'\frac': 'frac', r'\sqrt': 'sqrt', r'\to': 'arrow',
    r'\infty': 'oo', r'\cdot': '*', r'\pi': 'pi', r'\theta': 'theta',
}
NAMES = "( ) + - 0 1 2 3 4 5 6 7 8 9 = x y".split()
NAMES += ['frac', 'sqrt', 'lim', 'arrow', 'oo', '*', '/', '.', '|', 'pi', 'theta']
NAMES += ['sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'ln', 'log']
NAMES += [c for c in 'abcdeghknprstuvwz' if c not in NAMES]


def normalize(label):
    return ALIASES.get(label, label.lstrip('\\'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-batch', type=int, default=2000,
                        help='Maximum eligible expressions per batch; 0 includes all.')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/advanced_v2')
    args = parser.parse_args()
    if args.per_batch < 0:
        parser.error('--per-batch must be nonnegative')
    destination = args.output.resolve()
    if destination.exists():
        raise SystemExit('Output already exists. Choose a new --output directory.')
    sources = sorted((ROOT / 'data/aida_calculus').glob('batch_*/JSON/*.json'))
    if not sources:
        raise SystemExit('No Aida JSON annotation files found.')
    # The old detector saw crops of these originals. Keep every matching equation
    # in training, including other fonts/UUIDs with the same LaTeX expression.
    old_images = ROOT / 'data/combined/images/train'
    if not old_images.exists():
        raise SystemExit('Original training split is required to audit checkpoint overlap.')
    old_ids = {p.stem.rsplit('_', 1)[0] for p in old_images.iterdir()}
    records, old_equations = [], set()
    for source in sources:
        entries = json.loads(source.read_text())
        for entry in entries:
            equation = ''.join(entry['latex'].split())
            group = hashlib.sha256(equation.encode()).hexdigest()
            if entry['uuid'] in old_ids:
                old_equations.add(group)
            data = entry['image_data']
            # Drop the large per-symbol mask strings before retaining metadata.
            records.append(dict(uuid=entry['uuid'], latex=entry['latex'], group=group,
                                filename=entry['filename'], source=source,
                                image_data={key: data[key] for key in (
                                    'visible_latex_chars', 'xmins_raw', 'ymins_raw',
                                    'xmaxs_raw', 'ymaxs_raw')}))
        del entries
        print('Indexed', source.parent.parent.name, flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=destination.name + '.building-', dir=destination.parent))
    print('Building in', output, flush=True)
    for split in ('train', 'val', 'test'):
        for kind in ('images', 'labels'):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
    manifest, seen, counts = [], set(), collections.Counter()
    for source in sources:
        entries = [entry for entry in records if entry['source'] == source]
        entries.sort(key=lambda e: hashlib.sha256(e['uuid'].encode()).hexdigest())
        accepted = 0
        for entry in entries:
            if entry['uuid'] in seen:
                continue
            data = entry['image_data']
            labels = [normalize(c) for c in data['visible_latex_chars']]
            if not labels or any(label not in NAMES for label in labels):
                counts['unsupported'] += 1
                continue
            image_path = source.parent.parent / 'background_images' / entry['filename']
            if not image_path.exists():
                counts['missing'] += 1
                continue
            # Split by equation text, keeping font variants of an equation together.
            group = entry['group']
            bucket = int(group[:8], 16) % 10
            split = 'train' if group in old_equations else (
                'test' if bucket == 0 else 'val' if bucket == 1 else 'train')
            with Image.open(image_path) as image:
                width, height = image.size
                if any(len(data[key]) != len(labels) for key in (
                    'xmins_raw', 'ymins_raw', 'xmaxs_raw', 'ymaxs_raw')):
                    counts['invalid'] += 1
                    continue
                boxes = list(zip(data['xmins_raw'], data['ymins_raw'],
                                 data['xmaxs_raw'], data['ymaxs_raw']))
                if len(boxes) != len(labels):
                    counts['invalid'] += 1
                    continue
                lines = []
                for label, (x0, y0, x1, y1) in zip(labels, boxes):
                    x0, y0 = max(0, x0), max(0, y0)
                    x1, y1 = min(width, x1), min(height, y1)
                    if x1 <= x0 or y1 <= y0:
                        break
                    lines.append(f'{NAMES.index(label)} {(x0+x1)/2/width:.7f} {(y0+y1)/2/height:.7f} {(x1-x0)/width:.7f} {(y1-y0)/height:.7f}')
                if len(lines) != len(labels):
                    counts['invalid'] += 1
                    continue
                image = image.convert('RGB')
                image.thumbnail((1280, 1280))
                name = entry['uuid']
                image.save(output / 'images' / split / f'{name}.jpg', quality=95)
            (output / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines))
            manifest.append(dict(id=name, split=split, group=group, latex=entry['latex'],
                                 source=str(source.relative_to(ROOT)), labels=labels))
            seen.add(name)
            counts[split] += 1
            accepted += 1
            if args.per_batch and accepted >= args.per_batch:
                break
        del entries
        print(source.parent.parent.name, dict(counts), flush=True)
    (output / 'data.yaml').write_text(yaml.safe_dump(dict(
        path=str(destination), train='images/train', val='images/val',
        test='images/test', names=dict(enumerate(NAMES))), sort_keys=False))
    (output / 'manifest.json').write_text(json.dumps(manifest))
    frequencies = {split: dict(collections.Counter(label for row in manifest
                   if row['split'] == split for label in row['labels']))
                   for split in ('train', 'val', 'test')}
    groups = {split: {row['group'] for row in manifest if row['split'] == split}
              for split in ('train', 'val', 'test')}
    if any(not groups[split] for split in groups):
        raise SystemExit(f'An evaluation split is empty. Inspect staging directory {output}.')
    if groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']:
        raise RuntimeError('Equation leakage across splits')
    if (groups['val'] | groups['test']) & old_equations:
        raise RuntimeError('Evaluation overlaps the original checkpoint training equations')
    missing = [name for name in NAMES if not frequencies['train'].get(name)]
    if missing:
        raise SystemExit(f'No training samples for {missing}. Increase --per-batch. Staging: {output}')
    sparse = {name: frequencies['train'].get(name, 0) for name in NAMES
              if frequencies['train'].get(name, 0) < 50}
    (output / 'audit.json').write_text(json.dumps(dict(
        counts=counts, classes=frequencies, sparse_training_classes=sparse,
        original_training_equations=len(old_equations),
        evaluation_overlap_with_original_training=0,
        per_batch=args.per_batch, source='Aida complete expressions'), indent=2))
    os.rename(output, destination)
    print('Sparse classes (fewer than 50 training boxes):', sparse, flush=True)
    print('Complete', dict(counts), flush=True)


if __name__ == '__main__':
    main()
