# Expanded math detector

For the notebook workflow, open `notebooks/advanced_math_upgrade.ipynb`, select
the existing **ml Python 3.11 kernel**, and run its numbered stages in order.
Preparation, training and evaluation are implemented directly in separate cells.
The final cells run prediction, parsing, checks, and app launch/stop controls.
Training, evaluation and prediction explicitly select MPS. The notebook cells
are unexecuted. A completed dataset can be reused by skipping stages 4–6.

Run commands from the project root in the existing `ml` Conda environment.

## Prepare full expressions

```sh
conda activate ml
python training/prepare_advanced.py
```

The default selects up to 2,000 eligible images from each of the ten Aida batches,
producing at most 20,000 complete expressions in `data/advanced_v2`. All symbol
boxes are retained, including fraction bars, roots, limit operators, arrows,
infinity, functions and variables. Exponents are digits placed above their bases.
There is no standalone handwritten exponent class.

The vocabulary contains 53 classes. The original 17 class IDs stay in their
original order. The remaining 36 classes are appended. `data.yaml` stores the
complete mapping. The audit reports per-class counts in each split and warns
about training classes with fewer than 50 boxes. Preparation fails if a training
class has no examples. Increase the sample count when coverage is insufficient.

To include all eligible images, choose a fresh output directory:

```sh
python training/prepare_advanced.py --per-batch 0 --output data/advanced_full
```

Preparation reads one large source JSON batch at a time, retaining only compact
box metadata across batches. It needs space for a new image dataset. Images are
resized to at most 1280 pixels on the longest side, with normalized boxes.
An interrupted preparation leaves a `.building-*` staging directory. A completed
dataset appears at the requested destination only after the split audit passes.
Existing destinations are refused. To retry, use another output path.

Splits are assigned by whitespace-normalized LaTeX expression, keeping font
variants together. Equations associated with original training crops are forced
into training. The audit verifies that validation and test equations do not
overlap the original checkpoint's recorded training split. This does not prove
independence from every historical experiment or semantically equivalent formula.

This version uses Aida's full expressions because they contain the needed limit
and fraction annotations. CROHME, HASYv2 and isolated xainano images are preserved
for subsequent handwritten-data expansion. Performance on new human handwriting
must be measured separately from the Aida test split.

## Fine-tune from the saved math model

```sh
python training/train_advanced.py
```

Initialization defaults to `runs/full_train/weights/best.pt`. Ultralytics transfers
compatible backbone, feature and localization weights, and remaps matching
classification outputs by name. Newly added classes start with newly initialized
outputs. Shape-incompatible tensors also initialize afresh. This starts a new
training schedule with a new optimizer state. The original checkpoint remains
available for comparison.

The code targets the installed Ultralytics 8.4.160 environment and checks for its
`cls_remap` capability. It selects MPS when available. Defaults are 80 epochs,
batch 4, image size 960, zero data-loader workers, no RAM image cache, and early
stopping after 15 epochs without improvement. The image size preserves small
superscripts and limit subscripts. Flipping, mosaic, cropping-related geometric
augmentation and rotation are disabled to preserve notation and whole expressions.

If memory is insufficient on your MacBook Air M2:

```sh
python training/train_advanced.py --batch 2 --imgsz 640
```

Lower image resolution may reduce small-symbol accuracy. CPU is available with
`--device cpu`. To use the full dataset, add
`--data data/advanced_full/data.yaml` to training and evaluation commands.

New runs are saved separately under `runs/advanced_train` (or an incremented
name if that already exists). The script prints the actual checkpoint path.
To continue an interrupted expanded run, use its own `last.pt`:

```sh
python training/train_advanced.py --resume runs/advanced_train/weights/last.pt
```

Resume retains the original expanded run's training settings. Pass the matching
`--data` argument if that run used a different prepared dataset.

## Evaluate and select the model

```sh
python training/train_advanced.py --evaluate --weights runs/advanced_train/weights/best.pt
```

Use the actual run path if it was incremented. Evaluation writes plots and
`evaluation.json`, including per-class precision, recall, AP50 and AP50–95, to
the printed evaluation directory. A class with no test instances cannot have
its accuracy established by this split. Inspect those counts in `audit.json`.
These metrics evaluate symbol detection. They do not measure correct complete
formula recognition or final answers.

Select the expanded checkpoint explicitly when starting the app:

```sh
MODEL_PATH="$PWD/runs/advanced_train/weights/best.pt" python app/app.py
```

The app reads labels from the checkpoint instead of a hard-coded class list.
Its default remains the original checkpoint until you select the expanded one.
Class-aware suppression allows root signs and contained symbols to coexist.

Spatial parsing now accepts a distinct `frac` bar, square-root overbars, raised
exponents, and a leading `lim` with a variable/arrow/target underneath. Functions
are clearest with parenthesized arguments. Finite limits are two-sided. Complex
layouts, nested limit placement, derivative notation, absolute-value bars and
ambiguous scope can require manual correction in the formula editor. Recognizing
the additional classes alone does not guarantee correct mathematical structure.

## Checks you can run

```sh
python -m unittest discover -s training -p 'test_*.py'
```

These cover synthetic spatial boxes and solver behavior. Also test real drawings
and photos after training, checking the displayed recognized expression before
accepting its answer.

The earlier preparation run produced `data/advanced`, containing 5,000 draft
images. The commands above use `data/advanced_v2` because it adds checkpoint-aware
split protection. No expanded-model training was run during the code-only update.
