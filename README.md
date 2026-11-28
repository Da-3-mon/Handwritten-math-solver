# Handwritten-math-solver
# Handwritten Math Solver

Draw a math expression on a whiteboard or upload a photo and crop the equation you want to solve. The app shows what it read, the answer, and the detected symbols so you can check how it interpreted your handwriting.

This project was built for the Intelligent Model Design course.

## What it can solve

| Type | Example | Expected answer |
|---|---|---|
| Arithmetic with multi-digit numbers | `12 + 34` | `46` |
| Stacked fractions | `8 + 4` above a fraction bar, with `3` below | `4` |
| Raised exponents | `(8 − 3)²` | `25` |
| Square roots | `√49 + 9` | `16` |
| Equations in one variable | `3x/4 + 6 = 9` | `x = 4` |
| Trigonometry in degrees | `sin(30)` | `1/2` |
| Natural logarithms | `ln(1)` | `0` |
| Limits | `lim` with `x → 3` below it and `x²` to its right | `9` |

## Run it on your Mac

Use Python 3.11. Open Terminal in the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app/app.py
```

Open **http://127.0.0.1:5001** in your browser. Both trained detectors are included, so you can run the app without training a model. To stop the server, press `Ctrl+C` in Terminal.

## How it works

1. **Capture the expression.** In Draw mode, the app re-reads the whiteboard after you finish a stroke. In Upload mode, drag a box around one equation in your photo.
2. **Detect the symbols.** Both YOLOv8n detectors receive the same equation image. The original 17-class model recognizes everyday handwritten symbols. The advanced 53-class model adds function names and structural marks such as `lim`, `sin`, square roots, and fraction bars.
3. **Combine and group.** The combined detector reconciles overlapping predictions. The digit-grouping code uses spacing and vertical alignment to decide when neighboring digits form a number such as `49`.
4. **Read the layout.** The parser uses symbol positions to decide what belongs under a square root, above or below a fraction bar, or in an exponent.
5. **Solve and display.** SymPy evaluates the resulting expression or solves the equation. The interface shows **Read as** beside **Answer**, making it possible to spot a misread before accepting the result.

## Evaluation

| Detector | Evaluation data | Precision | Recall | mAP50–95 |
|---|---|---:|---:|---:|
| Original, 17 classes | Mixed-data validation, 2,390 images | 98.6% | 95.8% | 96.1% |
| Advanced, 53 classes | Aida test, 1,833 images | 95.4% | 94.7% | 92.4% |

These scores measure how accurately each detector locates and labels individual symbols. Whole-expression accuracy also depends on grouping and layout. For example, missing the zero in `cot(90)` changes the answer even if every other symbol is correct.

In a diagnostic test on six trigonometric expressions cropped from one handwritten photo, the app returned the correct expression and answer for two crops. The project report includes all six outcomes and an analysis of the errors.

## Project files

| Path | Purpose |
|---|---|
| `app/app.py` | Flask server, image preparation, digit grouping, and solve endpoint |
| `app/combined_detector.py` | Runs the two detectors and reconciles their predictions |
| `app/parser_final.py` | Interprets mathematical layout and connects the parser to SymPy |
| `app/index.html` | Whiteboard, photo cropping, and results interface |
| `runs/` | Trained checkpoints and evaluation results |
| `notebooks/` | Pipeline development, model training, and experiments |
| `training/` | Data preparation, training scripts, and regression tests |
| `data/` | Class definitions and dataset audit |
| `Milestone4/` | Project report and presentation |

## Run the tests

From the project folder with the virtual environment active:

```bash
python -m unittest discover -s training
```

## Project report

[Read the Milestone 4 report (PDF)](Milestone4/Milestone4_Report.pdf)
