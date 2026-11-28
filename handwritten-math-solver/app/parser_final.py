"""Parse handwritten math from symbol boxes or tokens and evaluate it with SymPy."""
import ast
import re

import sympy as sp

VARS = {'x', 'y'}

def is_number(t): return t is not None and t.isdigit()
def is_var(t): return t in VARS

class ParseError(Exception):
    pass

# ---------- Step A: decide whether 'x' means multiply or the variable ----------
def resolve_x(tokens):
    out = []
    for i, t in enumerate(tokens):
        if t == 'x':
            prev = tokens[i - 1] if i > 0 else None
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            prev_ends_value = prev is not None and (is_number(prev) or prev == ')')
            next_starts_value = nxt is not None and (is_number(nxt) or nxt == '(')
            out.append('*' if (prev_ends_value and next_starts_value) else 'x')
        else:
            out.append(t)
    return out

# ---------- Step B: implicit multiplication (2x, 3(x+1), (a)(b), xy) ----------
def insert_implicit_mult(tokens):
    out = []
    for t in tokens:
        if out:
            p = out[-1]
            left_ok = is_number(p) or is_var(p) or p == ')'
            right_ok = is_number(t) or is_var(t) or t == '('
            both_numbers = is_number(p) and is_number(t)
            var_then_number = is_var(p) and is_number(t)
            if left_ok and right_ok and not both_numbers and not var_then_number:
                out.append('*')
        out.append(t)
    return out

# ---------- Step C: recursive-descent parser -> expression tree ----------
class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def eat(self, expected=None):
        t = self.peek()
        if t is None:
            raise ParseError("Unexpected end of expression")
        if expected is not None and t != expected:
            raise ParseError(f"Expected '{expected}' but found '{t}'")
        self.pos += 1
        return t

    def parse(self):
        tree = self.equation()
        if self.peek() is not None:
            raise ParseError(f"Unexpected token '{self.peek()}' at position {self.pos}")
        return tree

    def equation(self):
        left = self.expr()
        if self.peek() == '=':
            self.eat('=')
            return ('=', left, self.expr())
        return left

    def expr(self):                      # lowest precedence: + -
        node = self.term()
        while self.peek() in ('+', '-'):
            op = self.eat()
            node = (op, node, self.term())
        return node

    def term(self):                      # higher precedence: * /
        node = self.unary()
        while self.peek() in ('*', '/'):
            op = self.eat()
            node = (op, node, self.unary())
        return node

    def unary(self):                     # leading minus, e.g. -3
        if self.peek() == '-':
            self.eat()
            return ('neg', self.unary())
        return self.primary()

    def primary(self):                   # numbers, variables, ( ... )
        t = self.peek()
        if t is None:
            raise ParseError("Unexpected end of expression")
        if is_number(t):
            self.eat()
            return ('num', int(t))
        if is_var(t):
            self.eat()
            return ('var', t)
        if t == '(':
            self.eat('(')
            node = self.expr()
            self.eat(')')
            return node
        raise ParseError(f"Unexpected token '{t}'")

# ---------- Display helpers ----------
PREC = {'+': 1, '-': 1, '*': 2, '/': 2}

def to_string(node, parent_prec=0, right_side=False):
    k = node[0]
    if k == 'num': return str(node[1])
    if k == 'var': return node[1]
    if k == '=': return to_string(node[1]) + '=' + to_string(node[2])
    if k == 'neg':
        s = '-' + to_string(node[1], 3)
        return f'({s})' if (right_side or parent_prec >= 2) else s
    op, l, r = node
    prec = PREC[op]
    s = to_string(l, prec) + op + to_string(r, prec, right_side=True)
    wrap = prec < parent_prec or (right_side and prec == parent_prec)
    return f'({s})' if wrap else s

def tree_lines(node, indent=0):
    pad = '    ' * indent
    k = node[0]
    if k == 'num': return [f"{pad}{node[1]}"]
    if k == 'var': return [f"{pad}{node[1]}"]
    if k == 'neg': return [f"{pad}neg"] + tree_lines(node[1], indent + 1)
    return [f"{pad}{k}"] + tree_lines(node[1], indent + 1) + tree_lines(node[2], indent + 1)

# ---------- Step D: tree -> SymPy -> answer ----------
def to_sympy(node):
    k = node[0]
    if k == 'num': return sp.Integer(node[1])
    if k == 'var': return sp.Symbol(node[1])
    if k == 'neg': return -to_sympy(node[1])
    if k == '=': return sp.Eq(to_sympy(node[1]), to_sympy(node[2]))
    op, l, r = node
    L, R = to_sympy(l), to_sympy(r)
    if op == '+': return L + R
    if op == '-': return L - R
    if op == '*': return L * R
    if op == '/':
        if R == 0:
            raise ZeroDivisionError("Division by zero in expression")
        return L / R

def solve_tokens(tokens):
    cleaned = insert_implicit_mult(resolve_x(tokens))
    tree = Parser(cleaned).parse()
    expr = to_sympy(tree)
    result = {'tokens_cleaned': cleaned, 'tree': tree, 'text': to_string(tree)}
    if isinstance(expr, sp.Eq):
        syms = sorted(expr.free_symbols, key=str)
        if not syms:
            result['kind'], result['answer'] = 'check', bool(expr)
        elif len(syms) == 1:
            result['kind'] = 'equation'
            result['variable'] = str(syms[0])
            result['answer'] = sp.solve(expr, syms[0])
        else:
            raise ParseError("Equations with more than one variable aren't supported yet")
    else:
        result['kind'], result['answer'] = 'value', expr
    return result

def format_result(result):
    """Human-readable answer string for the UI."""
    kind, ans = result['kind'], result['answer']
    if kind == 'equation':
        if not ans:
            return f"no solution for {result['variable']}"
        return f"{result['variable']} = " + ", ".join(str(a) for a in ans)
    if kind == 'check':
        return "True: both sides are equal" if ans else "False: the two sides are not equal"
    s = str(ans)
    if isinstance(ans, sp.Rational) and not ans.is_Integer:
        s += f"  (≈ {float(ans):.4f})"
    return s


# Advanced notation, spatial layout and formula evaluation.

TRIG_FUNCTIONS = ("sin", "cos", "tan", "cot", "sec", "csc")
FUNCTIONS = {name: getattr(sp, name) for name in
             (*TRIG_FUNCTIONS, 'sqrt', 'log', 'exp', 'Abs')}
FUNCTIONS['cosec'] = sp.csc
TRIG_FUNCTIONS += ('cosec',)
FUNCTIONS['ln'] = sp.log


class UndefinedAngle(Exception):
    pass


class LimitDoesNotExist(ParseError):
    pass


def two_sided_limit(expression, variable, point):
    if point in (sp.oo, -sp.oo):
        return sp.limit(expression, variable, point)

    left = sp.limit(expression, variable, point, dir='-')
    right = sp.limit(expression, variable, point, dir='+')

    if left != right:
        infinity = {sp.oo: "+∞", -sp.oo: "−∞"}
        raise LimitDoesNotExist(
            f"From the left: {infinity.get(left, left)}. From the right: {infinity.get(right, right)}."
        )

    return left

FUNCTIONS.update(limit=two_sided_limit, diff=sp.diff, integrate=sp.integrate)
SYMBOLS = {name: sp.Symbol(name) for name in 'abcdeghknprstuvwxyz'}
SYMBOLS.update(pi=sp.pi, E=sp.E, e=sp.E, oo=sp.oo, theta=sp.Symbol('theta'))


def evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if abs(node.value) > 1000000:
            raise ParseError('Number is too large.')
        return sp.Rational(str(node.value))
    if isinstance(node, ast.Name) and node.id in SYMBOLS:
        return SYMBOLS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Tuple):
        return tuple(evaluate(item) for item in node.elts)
    if isinstance(node, ast.BinOp):
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ParseError('Division by zero.')
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.is_number and abs(right) > 100:
                raise ParseError('Exponent must be between -100 and 100.')
            return left ** right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in FUNCTIONS and not node.keywords:
            args = [evaluate(arg) for arg in node.args]
            if node.func.id in TRIG_FUNCTIONS:
                if len(args) != 1:
                    raise ParseError('A trigonometric function needs one angle in degrees.')
                args[0] = sp.rad(args[0])
            result = FUNCTIONS[node.func.id](*args)
            if node.func.id in TRIG_FUNCTIONS and result == sp.zoo:
                raise UndefinedAngle
            return result
    raise ParseError('This expression contains unsupported notation.')


def solve_formula(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 400:
        raise ParseError('Enter a formula of 1–400 characters.')
    text = text.replace('^', '**').replace('×', '*').replace('÷', '/').replace('∞', 'oo')
    text = re.sub(r'(\d)([a-zA-Z]|\()', r'\1*\2', text)
    text = re.sub(r'\)(?=[a-zA-Z0-9(])', ')*', text)
    text = re.sub(r'\b([abcdeghknprstuvwxyz])\(', r'\1*(', text)
    parts = text.split('=')
    if len(parts) > 2:
        raise ParseError('Enter one equation at a time.')
    try:
        trees = [ast.parse(part.strip(), mode='eval') for part in parts]
        if sum(sum(1 for _ in ast.walk(tree)) for tree in trees) > 160:
            raise ParseError('Formula is too complex.')
        values = [evaluate(tree.body) for tree in trees]
        if len(values) == 2:
            symbols = sorted(set().union(*(value.free_symbols for value in values)), key=str)
            if not symbols:
                answer = str(sp.simplify(values[0] - values[1]) == 0)
            elif len(symbols) == 1:
                solutions = sp.solveset(values[0] - values[1], symbols[0], domain=sp.S.Reals)
                if solutions.has(sp.ConditionSet):
                    return dict(status='unresolved', expression=text, answer='', tokens=[], boxes=[],
                                message='No explicit solution found. Check the recognized equation.')
                answer = f'{symbols[0]} ∈ {solutions}'
            else:
                raise ParseError('Use one unknown per equation.')
        else:
            value = sp.simplify(values[0])
            answer = str(value)
            numeric_root = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                               and node.func.id == 'sqrt' for node in ast.walk(trees[0]))
            if numeric_root and value.is_number and value.is_real and value.is_finite and not value.is_Integer:
                rounded = format(value.evalf(max(20, len(str(abs(int(value)))) + 8)), '.3f')
                answer = rounded.rstrip('0').rstrip('.')
                if answer == '-0':
                    answer = '0'
            elif value.is_real and value.is_number and value.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
                answer += f" ≈ {value.evalf(7)}"
        return dict(status='ok', expression=text, answer=answer,
                    tree='\n'.join(ast.dump(tree, indent=2) for tree in trees),
                    tokens=[], boxes=[])
    except UndefinedAngle:
        return dict(status='ok', expression=text, answer='Undefined', message='This trigonometric function has a zero denominator at this angle.', tree='', tokens=[], boxes=[])
    except LimitDoesNotExist as exc:
        return dict(status="ok", expression=text, answer="The two-sided limit does not exist.",
                    message=str(exc), tree="", tokens=[], boxes=[])
    except (SyntaxError, TypeError, ValueError, NotImplementedError, RecursionError, AttributeError) as exc:
        raise ParseError(f'Could not evaluate formula: {exc}') from exc


def spatial_tokens(symbols, group_digits, depth=0):
    """Collapse fraction regions recursively, then attach raised symbol groups."""
    if depth > 12:
        raise ParseError('Too many nested spatial groups.')
    if not symbols:
        return []
    items = [dict(symbol, tokens=symbol.get('tokens', [symbol['label']])) for symbol in symbols]
    # Within a parenthesized numeric angle allow the wider spacing of handwritten digits.
    ordered = sorted(items, key=lambda s: (s['x0'] + s['x1']) / 2)
    for i, word in enumerate(ordered[:-3]):
        if word['label'] not in TRIG_FUNCTIONS or ordered[i+1]['label'] != '(':
            continue
        j = i+2
        while j < len(ordered) and ordered[j]['label'].isdigit():
            j += 1
        digits = ordered[i+2:j]
        if len(digits) < 2 or j == len(ordered) or ordered[j]['label'] != ')':
            continue
        if all(min(a['y1'], b['y1']) - max(a['y0'], b['y0']) >= .55*min(a['y1']-a['y0'], b['y1']-b['y0'])
               and b['x0']-a['x1'] < max(a['y1']-a['y0'], b['y1']-b['y0'])
               for a,b in zip(digits, digits[1:])):
            value = ''.join(d['label'] for d in digits)
            items = [s for s in items if s not in digits]
            items.append(dict(digits[0], label=value, tokens=[value], x1=digits[-1]['x1']))
    limits = [s for s in items if s['label'] == 'lim']
    if limits:
        limit = min(limits, key=lambda s: s['x0'])
        width = limit['x1'] - limit['x0']
        height = limit['y1'] - limit['y0']
        arrows = [s for s in items if s['label'] == 'arrow'
                  and abs(s['x0'] - limit['x0']) < 2 * width
                  and (s['y0'] + s['y1']) / 2 > (limit['y0'] + limit['y1']) / 2]
        if len(arrows) != 1:
            raise ParseError('Write the variable, arrow, and approach value together directly below lim.')
        arrow = arrows[0]
        center = (arrow['y0'] + arrow['y1']) / 2
        subscript = [s for s in items if s is not limit
                     and abs((s['y0'] + s['y1']) / 2 - center) < max(height * 0.7, arrow['y1'] - arrow['y0'])
                     and limit['x0'] - width < s['x0'] < arrow['x1'] + 2 * width]
        subscript.sort(key=lambda s: s['x0'])
        # The approach clause ends at the first large horizontal gap.
        if arrow in subscript:
            start = subscript.index(arrow)
            for j in range(start + 1, len(subscript)):
                if subscript[j]['x0'] - subscript[j - 1]['x1'] > max(width / 3, arrow['x1'] - arrow['x0']):
                    subscript = subscript[:j]
                    break
        if arrow not in subscript:
            raise ParseError('Could not locate the limit approach value.')
        pivot = subscript.index(arrow)
        variable, target = subscript[:pivot], subscript[pivot + 1:]
        if len(variable) != 1 or variable[0]['label'] not in SYMBOLS or not target:
            raise ParseError('Use lim with one variable and an approach value below it.')
        body = [s for s in items if s is not limit and s not in subscript]
        if not body or any(s['x0'] < limit['x0'] for s in body):
            raise ParseError('Place the complete limit expression to the right of lim.')
        return (['limit', '('] + spatial_tokens(body, group_digits, depth + 1)
                + [',', variable[0]['label'], ',']
                + spatial_tokens(target, group_digits, depth + 1) + [')'])
    # A root's box includes the overbar. Symbols under it belong to its argument.
    for root in sorted(items, key=lambda s: s['x1'] - s['x0'], reverse=True):
        if root['label'] != 'sqrt' or root not in items:
            continue
        members = [s for s in items if s is not root
                   and root['x0'] < (s['x0'] + s['x1']) / 2 < root['x1']
                   and root['y0'] <= (s['y0'] + s['y1']) / 2 <= root['y1']]
        if not members:
            raise ParseError('Could not identify the expression under the square root.')
        digits = sorted(members, key=lambda s: s['x0'])
        if all(s['label'].isdigit() for s in digits) and all(
                min(a['y1'], b['y1']) - max(a['y0'], b['y0']) >= .6 * min(a['y1']-a['y0'], b['y1']-b['y0'])
                and b['x0'] - a['x1'] <= .5 * min(a['y1']-a['y0'], b['y1']-b['y0'])
                for a, b in zip(digits, digits[1:])):
            argument = [''.join(s['label'] for s in digits)]
        else:
            argument = spatial_tokens(members, group_digits, depth + 1)
        tokens = ['sqrt', '('] + argument + [')']
        items = [s for s in items if s not in members and s is not root]
        items.append(dict(root, label='group', tokens=tokens))
    for bar in sorted(items, key=lambda s: s['x1'] - s['x0'], reverse=True):
        if bar['label'] not in ('-', 'frac') or bar not in items:
            continue
        width = bar['x1'] - bar['x0']
        if bar['label'] == '-' and width < 2 * max(1, bar['y1'] - bar['y0']):
            continue
        aligned = [s for s in items if s is not bar and
                   bar['x0'] <= (s['x0'] + s['x1']) / 2 <= bar['x1']]
        # The detector's bar box can extend into nearby ink, especially on a sloped bar.
        midline = (bar['y0'] + bar['y1']) / 2
        above = [s for s in aligned if (s['y0'] + 3 * s['y1']) / 4 <= midline and bar['y0'] - s['y1'] < width]
        below = [s for s in aligned if (3 * s['y0'] + s['y1']) / 4 >= midline and s['y0'] - bar['y1'] < width]
        if not above or not below:
            if bar['label'] == 'frac':
                raise ParseError('Fraction needs a numerator above its bar and a denominator below.')
            continue
        numerator = spatial_tokens(above, group_digits, depth + 1)
        denominator = spatial_tokens(below, group_digits, depth + 1)
        members = above + below + [bar]
        items = [s for s in items if s not in members]
        items.append(dict(label='fraction', tokens=['('] + numerator + [')', '/', '('] + denominator + [')'],
                          x0=min(s['x0'] for s in members), x1=max(s['x1'] for s in members),
                          y0=min(s['y0'] for s in members), y1=max(s['y1'] for s in members)))
    items.sort(key=lambda s: s['x0'])
    result, baseline = [], []
    i = 0
    while i < len(items):
        base = items[i]
        height = max(1, base['y1'] - base['y0'])
        exponent_height_ratio = 0.45 if base['label'] == 'fraction' else 0.55
        raised = []
        j = i + 1
        if base['label'].isdigit() or base['label'] in SYMBOLS or base['label'] in (')', 'fraction', 'group'):
            while j < len(items):
                candidate = items[j]
                if candidate['label'] == '=':
                    break
                if candidate['y1'] > base['y0'] + height * exponent_height_ratio or candidate['x0'] - items[j-1]['x1'] > height:
                    break
                raised.append(candidate)
                j += 1
        if raised and raised[-1]['label'] in ('+', '-'):
            # A raised sign needs an operand. Return a trailing binary sign to the baseline.
            raised.pop()
            j -= 1
        if raised or base['label'] in ('fraction', 'group'):
            if raised and base['label'].isdigit():
                result.extend(group_digits(baseline + [base]))
            else:
                result.extend(group_digits(baseline))
                if raised and base['label'] == 'fraction':
                    result.extend(['('] + base['tokens'] + [')'])
                else:
                    result.extend(base['tokens'])
            baseline = []
            if raised:
                result.extend(['^', '('] + spatial_tokens(raised, group_digits, depth + 1) + [')'])
            i = j
        else:
            baseline.append(base)
            i += 1
    tokens = result + group_digits(baseline)
    # Functions with parentheses have an explicit scope. For unparenthesized
    # functions, accept only one adjacent value, including its exponent.
    i = 0
    while i < len(tokens):
        if tokens[i] in FUNCTIONS and (i + 1 == len(tokens) or tokens[i + 1] != '('):
            if i + 1 == len(tokens) or not (tokens[i + 1].isdigit() or tokens[i + 1] in SYMBOLS):
                raise ParseError('Write function arguments in parentheses.')
            end = i + 2
            if end < len(tokens) and tokens[end] == '^':
                end += 1
                nesting = 0
                while end < len(tokens):
                    nesting += (tokens[end] == '(') - (tokens[end] == ')')
                    end += 1
                    if nesting == 0:
                        break
            tokens.insert(end, ')')
            tokens.insert(i + 1, '(')
            i = end + 2
        else:
            i += 1
    if 'arrow' in tokens:
        raise ParseError('Detected an arrow without a recognized limit. Write lim above the approach arrow.')
    if '|' in tokens:
        raise ParseError('A vertical bar was detected. Handwritten absolute-value bars are currently unsupported.')
    return tokens


def tokens_to_formula(tokens):
    """Insert multiplication without merging two separately grouped numbers."""
    output = []
    for i, token in enumerate(tokens):
        if i:
            previous = tokens[i - 1]
            if previous.isdigit() and token.isdigit():
                raise ParseError('Two separate numbers were detected. Correct the digit spacing or insert an operator.')
            left_value = previous.isdigit() or previous in SYMBOLS or previous == ')'
            right_value = token.isdigit() or token in SYMBOLS or token in FUNCTIONS or token == '('
            if left_value and right_value:
                output.append('*')
        output.append(token)
    return ''.join(output)
