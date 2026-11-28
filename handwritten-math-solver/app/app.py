"""
Handwritten Math Solver - live whiteboard backend.

Run:   python app.py
Open:  http://127.0.0.1:5001
"""
import base64
import io
import os
import threading

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from combined_detector import CombinedDetector

from parser_final import (ParseError, format_result, solve_formula, solve_tokens,
                          spatial_tokens, tokens_to_formula, tree_lines)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTOR_MODE = os.environ.get('DETECTOR_MODE', 'combined')
ORIGINAL_MODEL_PATH = os.environ.get('ORIGINAL_MODEL_PATH', os.path.join(
    BASE_DIR, '..', 'runs', 'full_train', 'weights', 'best.pt'))
ADVANCED_MODEL_PATH = os.environ.get('ADVANCED_MODEL_PATH', os.path.join(
    BASE_DIR, '..', 'runs', 'advanced_train', 'weights', 'best.pt'))

# ---- settings (override with environment variables if you need to) ----
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "..", "runs", "full_train", "weights", "best.pt"),
)
DEVICE = os.environ.get("DEVICE", "cpu")        # CPU measured ~41 ms/image, plenty fast; try DEVICE=mps if you like
CONF = float(os.environ.get("CONF", "0.5"))     # detection confidence threshold
DIGIT_CHARS = set("0123456789")
GAP_RATIO_THRESHOLD = 0.65
CROP_PAD = 20                                   # px of margin kept around the ink before detection
MIN_INK_PIXELS = 20                             # ignore stray specks

app = Flask(__name__)

# ---------------------------------------------------------------- model --
_model = None
_lock = threading.Lock()

def get_model():
    global _model
    if _model is None:
        if DETECTOR_MODE == 'combined':
            _model = CombinedDetector(ORIGINAL_MODEL_PATH, ADVANCED_MODEL_PATH)
            return _model
        if DETECTOR_MODE != 'single':
            raise ValueError('DETECTOR_MODE must be combined or single')
        from ultralytics import YOLO            # imported lazily so the server starts fast
        _model = YOLO(MODEL_PATH)
    return _model

# ------------------------------------------------------------ image I/O --
def decode_image(data_url):
    """data URL or raw base64 -> RGB PIL image (transparent areas become white)."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(data_url)))
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        img = bg
    return img.convert("RGB")

def crop_to_ink(img, pad=CROP_PAD, thresh=200):
    """Crop to the written area (+ margin). The training crops were tight like this too.
    Returns (cropped_image, (offset_x, offset_y)) or None if the board is blank."""
    gray = np.array(img.convert("L"))
    ys, xs = np.where(gray < thresh)
    if len(xs) < MIN_INK_PIXELS:
        return None
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(img.width, int(xs.max()) + pad + 1)
    y1 = min(img.height, int(ys.max()) + pad + 1)
    return img.crop((x0, y0, x1, y1)), (x0, y0)

PHOTO_PAD = 30                                  # margin added around an uploaded crop

def pad_image(img, pad=PHOTO_PAD):
    """Paper-coloured margin so symbols touching the crop edge are still detected."""
    fill = tuple(int(v) for v in np.median(np.array(img).reshape(-1, 3), axis=0))
    out = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), fill)
    out.paste(img, (pad, pad))
    return out

# ------------------------------------------- stage 1: detection (YOLO) --
def detect_symbols(img, offset=(0, 0)):
    with _lock:   # one prediction at a time
        if DETECTOR_MODE == 'combined':
            symbols = get_model().predict_symbols(img, device=DEVICE, confidence=CONF)
            ox, oy = offset
            for symbol in symbols:
                symbol['x0'] += ox
                symbol['x1'] += ox
                symbol['y0'] += oy
                symbol['y1'] += oy
            return symbols
        res = get_model().predict(img, conf=CONF, device=DEVICE,
                                  agnostic_nms=False, verbose=False)[0]
    ox, oy = offset
    symbols = []
    for box in res.boxes:
        x0, y0, x1, y1 = box.xyxy[0].tolist()
        symbols.append({
            "label": res.names[int(box.cls[0])],
            "x0": x0 + ox, "y0": y0 + oy, "x1": x1 + ox, "y1": y1 + oy,   # back to full-board coordinates
            "conf": float(box.conf[0]),
        })
    symbols.sort(key=lambda s: s["x0"])
    return symbols

def recover_fraction_bars(img, offset, symbols):
    """Find unboxed horizontal ink separating detected numerator and denominator."""
    gray = np.asarray(img.convert("L"))
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Trace continuous ink across the roof, which can extend past the YOLO box.
    ox, oy = offset
    _, strokes, components, _ = cv2.connectedComponentsWithStats(ink)
    measured_roots = []
    for root in sorted((s for s in symbols if s['label'] == 'sqrt'),
                       key=lambda s: s['conf'] or 0, reverse=True):
        if root not in symbols:
            continue
        height = root['y1'] - root['y0']
        # A detector can label the radical's descending hook as a digit.
        # Require that the ink inside that digit box belongs to the same
        # connected stroke as the roof, which continues beyond the digit.
        for digit in list(symbols):
            if not digit['label'].isdigit() or abs(digit['x0']-root['x0']) > .18*height:
                continue
            if abs(digit['y1']-root['y1']) > .2*height or digit['y1']-digit['y0'] < .65*height:
                continue
            x0, x1 = max(0, int(digit['x0']-ox)), int(digit['x1']-ox)+1
            y0, y1 = max(0, int(digit['y0']-oy)), int(digit['y1']-oy)+1
            region = strokes[y0:y1, x0:x1]
            ids, counts = np.unique(region[region>0], return_counts=True)
            if not len(ids):
                continue
            major = counts.argmax()
            x, y, w, h, _ = components[ids[major]]
            if (counts[major] >= .97*counts.sum() and x+w > x1+.25*height
                    and abs(y+oy-root['y0']) < .18*height and h >= .65*height):
                symbols.remove(digit)
        top = max(0, int(root['y0'] - oy - .08*height))
        bottom = min(ink.shape[0], int(root['y0'] - oy + .20*height)+1)
        band = ink[top:bottom]
        if not band.size:
            continue
        gap = max(1, round(height*.025))
        band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(band)
        for x, y, w, h, area in stats[1:]:
            if (w > 3*h and root['x0']-.15*height <= x+ox < root['x1']
                    and x+w+ox >= root['x1']-.12*height):
                root['x1'] = max(root['x1'], float(x+w+ox))
                measured_roots.append(root)
                break
        else:
            # A second detection of the same hook has no roof of its own.
            if any(abs(r['x0'] - root['x0']) < .45*height and
                   r['y0'] <= root['y0'] < r['y1'] and
                   r['x0'] < (root['x0']+root['x1'])/2 < r['x1'] for r in measured_roots):
                symbols.remove(root)
    ox, oy = offset
    # YOLO occasionally places a thin bar along the blank edge of the crop.
    for bar in [s for s in symbols if s["label"] == "frac"]:
        x0, x1 = max(0, int(bar["x0"] - ox) - 1), int(bar["x1"] - ox) + 2
        y0, y1 = max(0, int(bar["y0"] - oy) - 1), int(bar["y1"] - oy) + 2
        if not ink[y0:y1, x0:x1].any():
            symbols.remove(bar)
    ox, oy = offset
    for x, y, width, height, area in components[1:].tolist():
        if width < 5 * height or area < width:
            continue
        x0, y0 = x + ox, y + oy
        x1, y1 = x0 + width, y0 + height
        # Ignore ink already accounted for by a detected symbol (including =).
        if any(s["x0"] <= (x0 + x1) / 2 <= s["x1"] and
               s["y0"] - height / 2 <= (y0 + y1) / 2 <= s["y1"] + height / 2
               for s in symbols):
            continue
        aligned = [s for s in symbols if x0 <= (s["x0"] + s["x1"]) / 2 <= x1]
        if any(0 <= y0 - s["y1"] < width for s in aligned) and any(
                0 <= s["y0"] - y1 < width for s in aligned):
            symbols.append(dict(label="frac", x0=x0, x1=x1, y0=y0, y1=y1,
                                conf=None, source="layout"))


# ------------------------------------------------ stage 2: grouping ------
def group_digits(symbols):
    tokens, i = [], 0
    while i < len(symbols):
        sym = symbols[i]
        if sym["label"] in DIGIT_CHARS:
            group = [sym]
            while i + 1 < len(symbols) and symbols[i + 1]["label"] in DIGIT_CHARS:
                left, right = group[-1], symbols[i + 1]
                # Handwritten digits in the same number can have different widths.
                mean_width = ((left["x1"] - left["x0"]) + (right["x1"] - right["x0"])) / 2
                height = min(left["y1"] - left["y0"], right["y1"] - right["y0"])
                overlap = min(left["y1"], right["y1"]) - max(left["y0"], right["y0"])
                gap = right["x0"] - left["x1"]
                # A narrow 1 needs spacing proportional to digit height as well.
                max_gap = max(mean_width * GAP_RATIO_THRESHOLD, (0.40 if left["label"] == "1" else 0.30) * height)
                if overlap >= 0.5 * height and gap < max_gap:
                    group.append(symbols[i + 1])
                    i += 1
                else:
                    break
            tokens.append("".join(g["label"] for g in group))
        else:
            tokens.append(sym["label"])
        i += 1
    return tokens

# -------------------------------------------------------------- routes --
@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")

@app.post("/api/solve")
def api_solve():
    payload = request.get_json(silent=True) or {}
    try:
        img = decode_image(payload.get("image", ""))
    except Exception:
        return jsonify(status="error", message="Couldn't read the image data.",
                       boxes=[], tokens=[]), 400

    mode = payload.get("mode", "draw")
    if mode == "photo":
        # The user already cropped to one equation. Photos have coloured paper, so no ink-cropping here.
        crop_img, offset = pad_image(img), (-PHOTO_PAD, -PHOTO_PAD)
    else:
        cropped = crop_to_ink(img)
        if cropped is None:
            return jsonify(status="empty", message="Draw something to get started.",
                           boxes=[], tokens=[])
        crop_img, offset = cropped
    symbols = detect_symbols(crop_img, offset)
    recover_fraction_bars(crop_img, offset, symbols)
    if len(symbols) == 1 and symbols[0]['label'] == 'lim':
        return jsonify(status='incomplete', expression='lim', tokens=['lim'], boxes=symbols,
                       message='Write the variable and approach value below lim, then the expression to its right.')
    ordered = sorted(symbols, key=lambda s: s['x0'])
    if ordered and ordered[-1]['label'] in ('sin', 'cos', 'tan', 'sec', 'csc', 'cot'):
        name = ordered[-1]['label']
        tokens = group_digits(ordered)
        return jsonify(status='incomplete', expression=''.join(tokens), tokens=tokens, boxes=symbols,
                       message=f'Write the argument of {name}, for example {name}(0).')
    try:
        tokens = spatial_tokens(symbols, group_digits)
    except ParseError as exc:
        return jsonify(status="error", message=str(exc), boxes=symbols, tokens=[])
    out = {
        "boxes": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()} for s in symbols],
        "tokens": tokens,
        "expression": "".join((" " if i and tokens[i-1].isdigit() and t.isdigit() else "") + t
                              for i, t in enumerate(tokens)),
    }
    if not tokens:
        out.update(status="empty", message=("No symbols detected. Try a tighter crop and a sharper photo."
                                            if mode == "photo" else "No symbols detected. Try writing larger and darker."))
        return jsonify(out)

    try:
        if any(token not in {'(', ')', '+', '-', '=', 'x', 'y'} and not token.isdigit()
               for token in tokens):
            advanced = solve_formula(tokens_to_formula(tokens))
            out.update(advanced, boxes=out['boxes'], tokens=tokens)
            return jsonify(out)
        result = solve_tokens(tokens)
        out.update(status="ok",
                   expression=result["text"],
                   answer=format_result(result),
                   tokens_cleaned=result["tokens_cleaned"],
                   tree="\n".join(tree_lines(result["tree"])))
    except ParseError as e:
        msg = str(e)
        if msg.startswith("Unexpected end"):
            out.update(status="incomplete", message="Keep writing... the expression looks unfinished.")
        else:
            out.update(status="error", message=f"Can't read this as math yet: {msg}")
    except ZeroDivisionError:
        out.update(status="error", message="Division by zero.")
    return jsonify(out)

@app.post("/api/formula")
def api_formula():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(status="error", message="Expected a formula."), 400
    try:
        return jsonify(solve_formula(payload.get("formula")))
    except ParseError as exc:
        return jsonify(status="error", message=str(exc)), 400

if __name__ == "__main__":
    print('Detector mode:', DETECTOR_MODE)
    print('Loading checkpoints:', (ORIGINAL_MODEL_PATH, ADVANCED_MODEL_PATH)
          if DETECTOR_MODE == 'combined' else MODEL_PATH)
    get_model()
    print("Model ready. Open http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=False)
