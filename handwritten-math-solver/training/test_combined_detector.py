"""Regression checks for preserving original predictions during combination."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from combined_detector import merge_symbols


def symbol(label, x0, y0, x1, y1, confidence=0.9):
    return dict(label=label, x0=x0, y0=y0, x1=x1, y1=y1, conf=confidence)


class CombinedDetectorTests(unittest.TestCase):
    def test_plus_cannot_be_replaced_by_fraction_fragments(self):
        original = [symbol('+', 10, 10, 50, 50)]
        advanced = [symbol('frac', 10, 28, 50, 32), symbol('1', 28, 10, 32, 50)]
        self.assertEqual(merge_symbols(original, advanced), original)

    def test_disagreement_preserves_original_digit(self):
        original = [symbol('3', 0, 0, 20, 40, 0.7)]
        self.assertEqual(merge_symbols(original, [symbol('2', 0, 0, 20, 40)]), original)

    def test_adds_nonoverlapping_limit(self):
        original = [symbol('x', 80, 0, 100, 30)]
        limit = symbol('lim', 0, 0, 40, 30)
        self.assertEqual(merge_symbols(original, [limit]), [limit] + original)

    def test_limit_and_arrow_override_word_fragments(self):
        limit = symbol('lim', 10, 0, 50, 30)
        arrow = symbol('arrow', 28, 36, 42, 44)
        fragments = [symbol('6', 11, 1, 29, 28), symbol('1', 38, 8, 49, 30)]
        variable = symbol('x', 12, 33, 27, 48)
        target = symbol('2', 45, 33, 55, 48)
        self.assertEqual(merge_symbols(fragments + [variable, target], [arrow, limit]),
                         [limit, variable, arrow, target])
        self.assertEqual(merge_symbols(fragments, [limit]), fragments)

    def test_preserves_radicand_inside_root(self):
        digit = symbol('9', 20, 10, 30, 30)
        root = symbol('sqrt', 0, 0, 50, 40)
        self.assertEqual(merge_symbols([digit], [root]), [root, digit])

    def test_empty_original_does_not_invent_shared_classes(self):
        self.assertEqual(merge_symbols([], [symbol('3', 0, 0, 20, 30)]), [])


if __name__ == '__main__':
    unittest.main()
