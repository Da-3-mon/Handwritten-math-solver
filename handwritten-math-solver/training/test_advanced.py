"""Regression checks runnable without loading or training YOLO."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from parser_final import ParseError, solve_formula, spatial_tokens, tokens_to_formula
from app import group_digits


def box(label, x, y, width, height):
    return dict(label=label, x0=x, y0=y, x1=x + width, y1=y + height)


class AdvancedMathTests(unittest.TestCase):
    def formula(self, boxes):
        return tokens_to_formula(spatial_tokens(boxes, group_digits))

    def test_fraction(self):
        expression = self.formula([box('1', 20, 0, 12, 20),
                                   box('frac', 10, 25, 40, 3),
                                   box('2', 20, 35, 12, 20)])
        self.assertEqual(solve_formula(expression)['answer'], '1/2')

    def test_exponent_and_implicit_multiplication(self):
        expression = self.formula([box('2', 0, 25, 10, 30),
                                   box('x', 15, 25, 20, 30),
                                   box('2', 37, 5, 10, 15)])
        self.assertEqual(solve_formula(expression)['answer'], '2*x**2')

    def test_root(self):
        expression = self.formula([box('sqrt', 0, 0, 50, 40), box('9', 20, 10, 20, 25)])
        self.assertEqual(solve_formula(expression)['answer'], '3')

    def test_multi_digit_power_base(self):
        expression = self.formula([box('1', 0, 25, 10, 30),
                                   box('2', 12, 25, 15, 30),
                                   box('2', 29, 5, 10, 15)])
        self.assertEqual(solve_formula(expression)['answer'], '144')

    def test_limit_layout(self):
        expression = self.formula([box('lim', 20, 10, 40, 25),
                                   box('x', 10, 42, 10, 12),
                                   box('arrow', 25, 45, 15, 5),
                                   box('0', 45, 42, 10, 12),
                                   box('x', 90, 10, 20, 25)])
        self.assertEqual(expression, 'limit(x,x,0)')
        self.assertEqual(solve_formula(expression)['answer'], '0')

    def test_degree_angles(self):
        for formula, expected in [('sin(90)', '1'), ('cos(60)', '1/2'), ('tan(45)', '1')]:
            with self.subTest(formula=formula):
                self.assertEqual(solve_formula(formula)['answer'], expected)

    def test_two_sided_limit(self):
        self.assertEqual(solve_formula('limit(sin(x)/x,x,0)')['answer'], 'pi/180')
        result = solve_formula('limit(1/x,x,0)')
        self.assertEqual(result['status'], 'ok')
        self.assertIn('two-sided limit does not exist', result['answer'])

    def test_separated_numbers_are_not_concatenated(self):
        with self.assertRaises(ParseError):
            tokens_to_formula(['44', '5'])

    def test_restricted_syntax(self):
        for text in ("__import__('os')", 'x.__class__', '1/0'):
            with self.subTest(text=text), self.assertRaises(ParseError):
                solve_formula(text)


if __name__ == '__main__':
    unittest.main()
