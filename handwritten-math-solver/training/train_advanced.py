"""Fine-tune the saved math detector, or evaluate a completed expanded run."""
import argparse
import json
import os
from pathlib import Path

# Set before importing torch. Unsupported MPS operations may use the CPU.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/advanced_v2/data.yaml')
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/full_train/weights/best.pt')
    parser.add_argument('--resume', type=Path, help='Continue an interrupted expanded run from last.pt.')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate --weights on the held-out test split.')
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--name', default='advanced_train')
    args = parser.parse_args()
    if args.resume and args.evaluate:
        parser.error('--resume and --evaluate are mutually exclusive')
    if min(args.epochs, args.batch, args.imgsz) <= 0 or args.imgsz % 32 or args.workers < 0:
        parser.error('Use positive epochs/batch, an image size divisible by 32, and nonnegative workers.')
    if not args.data.is_file():
        parser.error('Prepare the dataset first with training/prepare_advanced.py.')
    checkpoint = (args.resume or args.weights).resolve()
    if not checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {checkpoint}')
    data = yaml.safe_load(args.data.read_text())
    names = data['names']
    expected = list(names.values()) if isinstance(names, dict) else names
    device = args.device
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable in this Python environment. Select --device cpu or use the ml environment.')
    print(f'Ultralytics {ultralytics.__version__}, Torch {torch.__version__}, device {device}')
    print(f'Dataset classes: {len(expected)}. Source weights: {checkpoint}')
    model = YOLO(str(checkpoint))
    source_names = list(model.names.values())
    if args.resume or args.evaluate:
        if source_names != expected:
            parser.error('The checkpoint class names/order differ from the expanded dataset.')
    if args.evaluate:
        metrics = model.val(data=str(args.data.resolve()), split='test', device=device,
                            imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                            project=str(ROOT / 'runs'), name=args.name + '_test',
                            plots=True, save_json=True)
        report = dict(checkpoint=str(checkpoint), split='test',
                      metrics={key: float(value) for key, value in metrics.results_dict.items()},
                      per_class_ap=[dict(name=expected[int(index)],
                                         precision=float(metrics.box.p[i]),
                                         recall=float(metrics.box.r[i]),
                                         ap50=float(metrics.box.ap50[i]),
                                         ap50_95=float(metrics.box.ap[i]))
                                    for i, index in enumerate(metrics.box.ap_class_index)])
        (Path(metrics.save_dir) / 'evaluation.json').write_text(json.dumps(report, indent=2))
        return
    if args.resume:
        model.train(resume=True, device=device, batch=args.batch, workers=args.workers)
        return
    if 'cls_remap' not in DEFAULT_CFG_DICT:
        parser.error('Use the existing ml environment with Ultralytics 8.4.160, which supports class-name transfer.')
    matched = [name for name in expected if name in source_names]
    print('Transferring existing classes:', ', '.join(matched))
    print('New classes:', ', '.join(name for name in expected if name not in source_names))
    model.train(
        data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
        imgsz=args.imgsz, device=device, workers=args.workers,
        project=str(ROOT / 'runs'), name=args.name, exist_ok=False,
        cls_remap=True, resume=False, pretrained=True,
        optimizer='AdamW', lr0=0.001, patience=15, seed=42,
        cache=False, amp=False, save=True, plots=True,
        # Flips and mosaic can change a symbol's meaning or sever a formula.
        fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0,
        degrees=0.0, shear=0.0, perspective=0.0, translate=0.0, scale=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.15,
    )
    print('New checkpoint:', Path(model.trainer.save_dir) / 'weights/best.pt')


if __name__ == '__main__':
    main()
