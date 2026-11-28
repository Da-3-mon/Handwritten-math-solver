"""Use the original handwriting detector with additional advanced-symbol detections."""
from pathlib import Path

LEGACY_NAMES = '( ) + - 0 1 2 3 4 5 6 7 8 9 = x y'.split()


def overlap_fraction(first, second):
    intersection = max(0, min(first['x1'], second['x1']) - max(first['x0'], second['x0'])) * max(
        0, min(first['y1'], second['y1']) - max(first['y0'], second['y0']))
    first_area = max(1, (first['x1'] - first['x0']) * (first['y1'] - first['y0']))
    second_area = max(1, (second['x1'] - second['x0']) * (second['y1'] - second['y0']))
    return intersection / min(first_area, second_area)


def merge_symbols(original, advanced):
    # Keep the original detector authoritative for its 17 classes. Confidence
    # scores from separately trained models are not calibrated against each other.
    merged = []
    for symbol in sorted(original, key=lambda item: item['conf'], reverse=True):
        # NMS can retain a tight box and a larger box around the same glyph.
        if any(old['label'] == symbol['label'] and overlap_fraction(old, symbol) > 0.85
               for old in merged):
            continue
        merged.append(dict(symbol))
    # A word-level lim box and its approach arrow corroborate each other.
    # The basic detector only knows single symbols and can split the word.
    limit_marks = []
    for limit in (item for item in advanced if item['label'] == 'lim'):
        width = limit['x1'] - limit['x0']
        for arrow in (item for item in advanced if item['label'] == 'arrow'):
            center_x = (arrow['x0'] + arrow['x1']) / 2
            if (limit['x0'] - width / 2 <= center_x <= limit['x1'] + width / 2
                    and 0 <= arrow['y0'] - limit['y1'] < width):
                limit_marks.extend([limit, arrow])
    for mark in limit_marks:
        if mark in merged:
            continue
        merged = [old for old in merged if not (
            mark['x0'] <= (old['x0'] + old['x1']) / 2 <= mark['x1']
            and mark['y0'] <= (old['y0'] + old['y1']) / 2 <= mark['y1']
            and overlap_fraction(mark, old) > 0.5)]
        merged.append(dict(mark))
    for symbol in sorted(advanced, key=lambda item: item['conf'], reverse=True):
        if symbol['label'] in LEGACY_NAMES:
            continue
        conflicts = [old for old in merged if overlap_fraction(old, symbol) > 0.5]
        if symbol['label'] == 'sqrt':
            # Root boxes include the radicand: contained digits are legitimate.
            conflicts = [old for old in conflicts if not (
                symbol['x0'] < old['x0'] and old['x1'] < symbol['x1']
                and symbol['y0'] <= old['y0'] and old['y1'] <= symbol['y1'])]
        if conflicts:
            continue
        merged.append(dict(symbol))
    return sorted(merged, key=lambda symbol: symbol['x0'])


def refine_limit_symbols(merged, original, advanced, confidence):
    """Reconcile competing detections within the approach row and the limit body."""
    def cx(box):
        return (box['x0'] + box['x1']) / 2

    def cy(box):
        return (box['y0'] + box['y1']) / 2

    def prefer(box):
        merged[:] = [old for old in merged if overlap_fraction(box, old) < 0.55]
        merged.append(box)

    # Use measured boxes from the second detector to complete delimiter pairs.
    for paren, mate in [('(', ')'), (')', '(')]:
        mates = [s for s in merged if s['label'] == mate]
        mates.extend(s for s in advanced if s['label'] == mate and s['conf'] >= max(0.85, confidence))
        for box in advanced:
            if box['label'] != paren or box['conf'] < max(confidence, 0.8):
                continue
            if not any(s['label'] == mate and (cx(box) < cx(s)) == (paren == '(')
                       and s['y0'] <= cy(box) <= s['y1'] for s in mates):
                continue
            if not any(s['label'] == paren and overlap_fraction(s, box) > 0.5 for s in merged):
                # A curved delimiter box can overlap its first or last operand.
                merged[:] = [s for s in merged if not (overlap_fraction(s, box) > 0.8
                             and abs(cx(s) - cx(box)) < (box['x1'] - box['x0']) / 4)]
                merged.append(box)

    for root in (s for s in advanced if s['label'] == 'sqrt' and s['conf'] >= max(confidence, 0.8)):
        inside = [s for s in advanced if s['label'] in LEGACY_NAMES
                  and s['conf'] >= confidence and root['x0'] < cx(s) < root['x1']
                  and root['y0'] < cy(s) < root['y1']]
        if inside:
            # Remove boxes spanning the radical stroke and a confirmed operand.
            for operand in sorted(inside, key=lambda s: s['conf']):
                prefer(operand)
            if root not in merged:
                merged.append(root)

    # Whole function words plus a matched pair of parentheses give a
    # stronger reading than digit fragments from the basic alphabet.
    for word in (s for s in advanced if s['label'] in ('sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'ln', 'log')
                 and s['conf'] >= confidence):
        prefer(word)
        row = sorted((s for s in advanced if cx(s) > word['x1']
                      and abs(cy(s) - cy(word)) <= word['y1'] - word['y0'] and s['conf'] >= confidence),
                     key=cx)
        if row and row[0]['label'] == '(':
            for j, symbol in enumerate(row[1:], 1):
                if symbol['label'] == ')':
                    for token in row[:j + 1]:
                        prefer(token)
                    # A letter-shaped loop can compete with a zero. Require both
                    # detectors to propose zero at the same spot inside the angle.
                    for fragment in row[1:j]:
                        if fragment['label'] != 'g':
                            continue
                        zero = next((b for b in original if b['label']=='0' and b['conf']>=confidence
                                     and overlap_fraction(b,fragment)>.8), None)
                        if zero and any(b['label']=='0' and overlap_fraction(b,zero)>.8 for b in advanced):
                            prefer(zero)
                    break

    for limit in [s for s in merged if s['label'] == 'lim']:
        width = limit['x1'] - limit['x0']
        arrows = [s for s in merged if s['label'] == 'arrow'
                  and limit['x0'] - width / 2 < cx(s) < limit['x1'] + width / 2
                  and 0 < cy(s) - limit['y1'] < width]
        if len(arrows) != 1:
            continue
        arrow = arrows[0]
        variables = [s for s in original + advanced if s['label'] in ('x', 'y')
                     and limit['x0'] - width / 2 < cx(s) < arrow['x0']
                     and abs(cy(s) - cy(arrow)) < max(arrow['y1'] - arrow['y0'], width / 4)]
        if variables:
            prefer(max(variables, key=lambda s: s['conf']))

        targets = [s for s in advanced if s['label'].isdigit() and s['conf'] >= max(confidence, 0.8)
                   and arrow['x1'] - width / 8 < cx(s) < arrow['x1'] + width
                   and abs(cy(s) - cy(arrow)) < width / 2]
        for target in targets:
            if not any(s['label'].isdigit() and overlap_fraction(s, target) > 0.6 for s in merged):
                prefer(target)

        body = [s for s in advanced if cx(s) > limit['x1']]
        for bar in (s for s in body if s['label'] == 'frac'):
            height = bar['y1'] - bar['y0']
            span = bar['x1'] - bar['x0']
            if height < 1 or span < 2 * height:
                continue
            aligned = [s for s in merged if s['label'] != 'frac'
                       and bar['x0'] <= cx(s) <= bar['x1']]
            if not (any(0 < cy(bar) - cy(s) < span for s in aligned)
                    and any(0 < cy(s) - cy(bar) < span for s in aligned)):
                continue
            if not any(s['label'] == 'frac' and overlap_fraction(s, bar) > 0.5 for s in merged):
                merged.append(bar)
            for op in (s for s in body if s['label'] in ('+', '-') and s['conf'] >= 0.85
                       and bar['x0'] <= cx(s) <= bar['x1'] and 0 < abs(cy(s) - cy(bar)) < span):
                prefer(op)
            if variables:
                label = max(variables, key=lambda s: s['conf'])['label']
                for var in (s for s in original if s['label'] == label and s['conf'] >= confidence
                            and bar['x0'] <= cx(s) <= bar['x1'] and 0 < abs(cy(s) - cy(bar)) < span):
                    if not any(s['label'] in ('sin', 'cos', 'tan', 'cot', 'csc', 'sec', 'sqrt', '(', ')')
                               and overlap_fraction(s, var) > 0.55 for s in merged):
                        prefer(var)
            for digit in (s for s in body if s['label'].isdigit() and s['conf'] >= 0.9
                          and bar['x0'] <= cx(s) <= bar['x1'] and 0 < abs(cy(bar) - cy(s)) < span):
                for old in list(merged):
                    if old['label'].isdigit() and overlap_fraction(old, digit) > 0.65 and (
                        old['label'] == digit['label'] or old['conf'] + 0.10 < digit['conf'] or digit.get('corroborated', False)
                    ):
                        merged.remove(old)
                if not any(s['label'] not in ('y', 'frac') and overlap_fraction(s, digit) > 0.5
                           for s in merged):
                    prefer(digit)
    return sorted(merged, key=lambda s: s['x0'])


def recover_log_call(image, symbols):
    """Check ambiguous ink immediately before a parenthesized argument."""
    import cv2
    import numpy as np

    ordered = sorted(symbols, key=lambda box: box['x0'])
    gray = None

    def components(boxes):
        nonlocal gray
        if gray is None:
            gray = np.asarray(image.convert('L'))
        x = max(0, int(min(b['x0'] for b in boxes)) - 3)
        y = max(0, int(min(b['y0'] for b in boxes)) - 3)
        right = int(max(b['x1'] for b in boxes)) + 4
        bottom = int(max(b['y1'] for b in boxes)) + 4
        patch = gray[y:bottom, x:right]
        if patch.size == 0:
            return []
        _, mask = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        parts = []
        for i, (px, py, w, h, area) in enumerate(stats[1:], 1):
            if h >= .18 * patch.shape[0] and area >= 5:
                parts.append((px, py, w, h, labels[py:py+h, px:px+w] == i))
        return sorted(parts, key=lambda part: part[0])

    def looks_like_ln(boxes):
        parts = components(boxes)
        if len(parts) != 2:
            return False
        x, y, w, h, _ = parts[0]
        nx, ny, nw, nh, arch = parts[1]
        if not (w < .32*h and .27*h < nh < .82*h and .4*nh < nw < 1.5*nh
                and -.12*h < nx-x-w < .35*h and abs((ny+nh)-(y+h)) < .22*h):
            return False
        # The n has two legs, separated by white space toward the baseline.
        legs = arch[int(.68*nh):int(.88*nh)].any(axis=0)
        return (legs[:max(1, nw//3)].any() and legs[2*nw//3:].any()
                and not legs[nw//2:2*nw//3].any())

    for i in range(len(ordered)-1, 0, -1):
        if ordered[i]['label'] != '(':
            continue
        start = i-1
        if ordered[start]['label'] not in ('ln', 'log'):
            if start and ordered[start]['label'] in ('x', 'n') and ordered[start-1]['label'] in ('(', '1', '|'):
                start -= 1
            elif ordered[start]['label'] != '6':
                continue
            if start and ordered[start-1]['label'] not in ('+', '-', '=', '('):
                continue
            prefix = ordered[start:i]
            if not looks_like_ln(prefix):
                continue
            word = dict(label='ln', x0=min(b['x0'] for b in prefix), x1=max(b['x1'] for b in prefix),
                        y0=min(b['y0'] for b in prefix), y1=max(b['y1'] for b in prefix),
                        source='word-ink', conf=None)
            ordered[start:i] = [word]
            i = start+1
        j = i+1
        while j < len(ordered) and ordered[j]['label'].isdigit():
            j += 1
        if j == i+1 or j >= len(ordered) or ordered[j]['label'] != '(':
            continue
        # Only reverse a delimiter whose stroke actually bows to the right.
        parts = components([ordered[j]])
        if parts:
            _, _, w, h, curve = max(parts, key=lambda part: part[3])
            bands = [np.where(curve[int(lo*h):max(int(lo*h)+1, int(hi*h))])[1]
                     for lo, hi in ((.03,.13), (.45,.55), (.87,.97))]
            if all(b.size for b in bands) and np.median(bands[1]) > max(np.median(bands[0]), np.median(bands[2])) + .15*w:
                ordered[j] = dict(ordered[j], label=')', source='delimiter-ink', conf=None)
    return ordered


def recover_trig_ink(image, symbols):
    """Inspect unassigned strokes around a recognized function and its numeric argument."""
    import cv2
    import numpy as np
    words = [s for s in symbols if s['label'] in ('cot', 'tan', 'sin', 'cos', 'csc', 'sec')]
    if not words:
        return symbols
    gray = np.asarray(image.convert('L'))
    flat = cv2.divide(gray, cv2.GaussianBlur(gray, (0, 0), 9), scale=255)
    _, mask = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    components = sorted((cv2.boundingRect(c) for c in contours), key=lambda b: b[0])
    for word in words:
        h = word['y1'] - word['y0']
        if word['label'] == 'sec':
            prefix = [(x,y,w,k) for x,y,w,k in components if
                      word['x0']-2.4*h < x < word['x0'] and .25*h < k < 2.1*h
                      and word['y0']-.3*h < y+k/2 < word['y1']+.2*h]
            if len(prefix) >= 2:
                (x,y,w,k),(u,v,a,b) = prefix[-2:]
                # C opens on its right; the following o encloses a hole.
                cs = mask[y:y+k,x:x+w]
                os = mask[v:v+b,u:u+a]
                holes = cv2.findContours(os, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[1]
                if (0 <= u-x-w < .45*h and abs(word['x0']-u-a) < .7*h and k > 1.18*b
                        and not cs[k*2//5:k*3//5,w*2//3:].any()
                        and holes is not None and any(t[3]>=0 for t in holes[0])):
                    symbols = [s for s in symbols if s is word or not
                               (x-.4*h <= (s['x0']+s['x1'])/2 <= u+a and
                                y <= (s['y0']+s['y1'])/2 <= y+k)]
                    word.update(label='cosec', x0=float(x))
        row = sorted((s for s in symbols if s['x0'] >= word['x1']-.1*h
                      and word['y0']-.5*h < (s['y0']+s['y1'])/2 < word['y1']+.5*h),
                     key=lambda s:(s['x0']+s['x1'])/2)
        if len(row)<3 or row[0]['label']!='(':
            continue
        j=1
        while j<len(row) and row[j]['label'].isdigit():
            j+=1
        if j<2 or j==len(row) or row[j]['label']!=')':
            continue
        digit,right=row[j-1],row[j]
        dh=digit['y1']-digit['y0']
        for x,y,w,k in components:
            if not (digit['x1'] <= x and x+w/2 < (right['x0']+right['x1'])/2
                    and .28*dh < w < 1.15*dh and .48*dh < k < 1.15*dh
                    and digit['y0'] < y+k/2 < digit['y1']):
                continue
            patch=np.pad(mask[y:y+k,x:x+w], 4)
            size=max(3,round(k*.12))
            closed=cv2.morphologyEx(patch,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size)))
            loops,hierarchy=cv2.findContours(closed,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None and any(t[3]>=0 and cv2.contourArea(c)>.22*w*k
                                              for c,t in zip(loops,hierarchy[0])):
                symbols.append(dict(label='0',x0=x,y0=y,x1=x+w,y1=y+k,conf=None,source='layout'))
                break
    return sorted(symbols,key=lambda s:s['x0'])


class CombinedDetector:
    def __init__(self, original_path, advanced_path):
        from ultralytics import YOLO
        for path in (original_path, advanced_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f'Model checkpoint missing: {path}')
        self.original = YOLO(str(original_path))
        self.advanced = YOLO(str(advanced_path))
        if list(self.original.names.values()) != LEGACY_NAMES:
            raise ValueError('Original checkpoint must contain the original 17 math classes.')
        if not {'lim', 'frac', 'sqrt', 'arrow'}.issubset(set(self.advanced.names.values())):
            raise ValueError('Advanced checkpoint lacks the expected math classes.')

    @staticmethod
    def detect(model, image, device, confidence, size, source):
        result = model.predict(image, conf=confidence, device=device, imgsz=size,
                               agnostic_nms=(source == 'original'), verbose=False)[0]
        symbols = []
        for box in result.boxes:
            x0, y0, x1, y1 = box.xyxy[0].tolist()
            symbols.append(dict(label=result.names[int(box.cls[0])], x0=x0, y0=y0,
                                x1=x1, y1=y1, conf=float(box.conf[0]), source=source))
        return sorted(symbols, key=lambda symbol: symbol['x0'])

    def _predict_once(self, image, device, confidence):
        candidate_conf = min(confidence, 0.25)
        original = self.detect(self.original, image, device, candidate_conf, 640, 'original')
        advanced = self.detect(self.advanced, image, device, candidate_conf, 960, 'advanced')
        supplemental = []
        labels = {s['label'] for s in advanced if s['conf'] >= confidence}
        limit_fraction = {'lim', 'arrow', 'frac'} <= labels
        trig_retry = bool(labels.intersection({'sin', 'cos', 'tan', 'sec', 'csc', 'cot'})) and ')' in labels and 'lim' not in labels
        if limit_fraction or trig_retry:
            # Tiny variables on shaded paper can fragment into separate letters.
            import cv2
            import numpy as np
            from PIL import Image
            gray = np.asarray(image.convert('L'))
            flat = cv2.divide(gray, cv2.GaussianBlur(gray, (0, 0), 7), scale=255)
            enhanced = Image.fromarray(cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)).convert('RGB')
            if trig_retry:
                # Parentheses touching a small argument often merge at one scale.
                from PIL import ImageOps
                white = enhanced.point(lambda value: 255 if value < 120 else 0).getbbox()
                views = [(enhanced, 0, 0)]
                if white:
                    ink = enhanced.crop(white)
                    pad = max(12, round(ink.height * 1.2))
                    views.append((ImageOps.expand(ink, pad, 'white'), white[0]-pad, white[1]-pad))
                found = False
                for view, ox, oy in views:
                    for size in (480, 960, 640):
                        retry = self.detect(self.advanced, view, device, confidence, size, 'advanced')
                        for token in retry:
                            token['x0'] += ox
                            token['x1'] += ox
                            token['y0'] += oy
                            token['y1'] += oy
                        ordered = sorted(retry, key=lambda s: (s['x0'] + s['x1']) / 2)
                        for left, arg, right in zip(ordered, ordered[1:], ordered[2:]):
                            if (left['label'] == '(' and arg['label'].isdigit() and right['label'] == ')'
                                    and min(left['conf'], arg['conf'], right['conf']) >= 0.75
                                    and left['x1'] < right['x0'] and left['y0'] <= (arg['y0'] + arg['y1']) / 2 <= left['y1']):
                                # A one-digit retry must account for the other detected digits.
                                if any(s['label'].isdigit() and s['conf'] >= confidence
                                       and left['x1'] < (s['x0']+s['x1'])/2 < (right['x0']+right['x1'])/2
                                       and left['y0'] < (s['y0']+s['y1'])/2 < left['y1']
                                       and overlap_fraction(s,arg) < .3 for s in original+advanced):
                                    continue
                                advanced = [s for s in advanced if not (left['x0'] <= (s['x0'] + s['x1']) / 2 <= right['x1']
                                            and left['y0'] <= (s['y0'] + s['y1']) / 2 <= left['y1'])]
                                advanced.extend((left, arg, right))
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
        if limit_fraction:
            verified = self.detect(self.advanced, enhanced, device, max(confidence, 0.85), 960, 'advanced')
            for candidate in advanced:
                if candidate['label'].isdigit():
                    candidate['corroborated'] = any(s['label'] == candidate['label']
                        and overlap_fraction(candidate, s) > 0.8 for s in verified)
            supplemental = [s for s in self.detect(self.original, enhanced, device, confidence, 640, 'original')
                            if s['label'] in ('x', 'y')]
        merged = merge_symbols([s for s in original if s['conf'] >= confidence],
                               [s for s in advanced if s['conf'] >= confidence])
        return refine_limit_symbols(merged, original + supplemental, advanced, confidence)

    def recover_word_regions(self, image, symbols, device, confidence):
        """Retry fragment clusters at operand starts, using local ink as evidence."""
        from PIL import ImageOps
        names = {'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'lim', 'ln', 'log'}
        ordered = sorted(symbols, key=lambda s: s['x0'])
        for i, first in enumerate(ordered):
            if i and ordered[i-1]['label'] not in ('+', '-', '=', '('):
                continue
            if first['label'] not in ('0', '1', '6', '(', '|', 'c'):
                continue
            region = []
            for item in ordered[i:i+4]:
                if region and item['label'] in names | {'+', '-', '=', 'arrow', 'frac', 'sqrt'}:
                    break
                if region and item['x0'] - region[-1]['x1'] > first['y1'] - first['y0']:
                    break
                region.append(item)
                if item['label'] == ')':
                    break
            if len(region) < 2 or any(item not in symbols for item in region):
                continue
            x0, y0 = min(s['x0'] for s in region), min(s['y0'] for s in region)
            x1, y1 = max(s['x1'] for s in region), max(s['y1'] for s in region)
            margin = max(4, round((y1-y0)*.08))
            crop = image.crop((max(0, int(x0)-margin), max(0, int(y0)-margin),
                               min(image.width, int(x1)+margin), min(image.height, int(y1)+margin)))
            bg = image.getpixel((0, 0))
            threshold = sum(bg[:3])/3 - 40
            mask = crop.convert('L').point(lambda v: 255 if v < threshold else 0)
            bounds = mask.getbbox()
            if not bounds:
                continue
            ink = crop.crop(bounds)
            pad = max(8, round(max(ink.size)*.25))
            view = ImageOps.expand(ink, pad, bg)
            hits = self.detect(self.advanced, view, device, max(confidence, .90), 320, 'advanced')
            words = [s for s in hits if s['label'] in names
                     and s['x0'] < pad + .25*ink.width and s['x1'] > pad + .75*ink.width]
            label = max(words, key=lambda s: s['conf'])['label'] if words else None
            score = max((s['conf'] for s in words), default=None)
            if not label and [s['label'] for s in region] == ['0','0','5']:
                # A handwritten C has an open right edge. A genuine leading zero closes there.
                c, o, _ = region
                w, h = c['x1']-c['x0'], c['y1']-c['y0']
                middle = image.crop((int(c['x0']+.6*w), int(c['y0']+.35*h),
                                     int(c['x0']+.84*w)+1, int(c['y0']+.65*h)+1)).convert('L')
                if o['y1']-o['y0'] < .8*h and middle.getextrema()[0] >= threshold:
                    label = 'cos'
            if label:
                symbols = [s for s in symbols if s not in region]
                symbols.append(dict(label=label, x0=x0, x1=x1, y0=y0, y1=y1,
                                    source='word-region', conf=score))
        symbols.sort(key=lambda s: s['x0'])
        for j, item in enumerate(symbols[1:], 1):
            if (item['label'] == '|' and symbols[j-1]['label'] in names - {'lim'}
                    and j+2 < len(symbols)):
                k = j+1
                while k < len(symbols) and symbols[k]['label'].isdigit():
                    k += 1
                if k > j+1 and k < len(symbols) and symbols[k]['label'] == ')':
                    item['label'] = '('
        return symbols

    def predict_symbols(self, image, device='cpu', confidence=0.5):
        symbols = self._predict_once(image, device, confidence)
        # In a tight crop a handwritten word can span most of the image.
        # Look for a confident whole word at a smaller scale before accepting digit fragments.
        trig_names = {'sin', 'cos', 'tan', 'cot', 'sec', 'csc'}
        if symbols and not any(s['label'] in trig_names or s['label'] == 'lim' for s in symbols):
            from PIL import ImageOps
            background = image.getpixel((0, 0))
            threshold = sum(background[:3]) / 3 - 40
            bounds = image.convert('L').point(lambda value: 255 if value < threshold else 0).getbbox()
            if bounds is None:
                return symbols
            ink = image.crop(bounds)
            pad = round(max(ink.size) * 1.1)
            padded = ImageOps.expand(ink, border=pad, fill=background)
            candidates = self.detect(self.advanced, padded, device, max(0.90, confidence), 640, 'advanced')
            words = [s for s in candidates if s['label'] in trig_names]
            if words:
                for s in candidates:
                    for key in ('x0', 'y0', 'x1', 'y1'):
                        s[key] += bounds[0 if key.startswith('x') else 1] - pad
                symbols = refine_limit_symbols(symbols, [], candidates, confidence)
        symbols = recover_log_call(image, symbols)
        symbols = self.recover_word_regions(image, symbols, device, confidence)
        symbols = recover_trig_ink(image, symbols)
        limits = [s for s in symbols if s['label'] == 'lim']
        arrows = [s for s in symbols if s['label'] == 'arrow']
        if len(limits) != 1 or len(arrows) != 1:
            return symbols

        def has_approach_variable(boxes, arrow):
            width = limits[0]['x1'] - limits[0]['x0']
            return any(s['label'] in ('x', 'y')
                       and 0 < arrow['x0'] - (s['x0'] + s['x1']) / 2 < width
                       and abs(s['y0'] + s['y1'] - arrow['y0'] - arrow['y1']) < width / 2
                       for s in boxes)

        if has_approach_variable(symbols, arrows[0]):
            return symbols
        # A second framing can resolve small symbols lost in YOLO's resize.
        from PIL import ImageOps
        pad = max(12, round(image.height * 0.10))
        padded = ImageOps.expand(image, border=pad, fill=image.getpixel((0, 0)))
        enhanced = ImageOps.autocontrast(padded.convert("L"), cutoff=1).convert("RGB")
        retry = self._predict_once(enhanced, device, confidence)
        retry_arrows = [s for s in retry if s['label'] == 'arrow']
        if (len(retry_arrows) == 1 and any(s['label'] == 'lim' for s in retry)
                and has_approach_variable(retry, retry_arrows[0])):
            for s in retry:
                for key in ('x0', 'y0', 'x1', 'y1'):
                    s[key] -= pad
            return retry
        return symbols
