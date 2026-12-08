"""PlantCLEF F1-avg-wo0 matches test.py when a species is predicted but not labelled."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.task1_plantclef import class_scores
from scripts.task1_results import f1_of, flight_mean, fmt_flight, species_f1
from utils.eval_utils import metrics_from_confusion


def confusion_with_a_false_species():
    """Class 1 is predicted and never labelled. Class 2 is labelled and missed. Class 3 is labelled."""
    conf = np.zeros((7, 7))
    conf[0, 0] = 1000
    conf[0, 1] = 4
    conf[2, 0] = 8
    conf[3, 3] = 10
    conf[3, 0] = 5
    return conf


class Task1F1(unittest.TestCase):
    def test_absent_species_drops_out_of_both_scorers(self):
        conf = confusion_with_a_false_species()
        plantclef = class_scores(conf)
        unet = metrics_from_confusion(conf)
        self.assertTrue(np.isnan(plantclef['F1'][1]))
        self.assertTrue(np.isnan(unet['F1'][1]))
        self.assertAlmostEqual(plantclef['F1-avg-wo0'], unet['F1-avg-wo0'])
        self.assertAlmostEqual(plantclef['F1-avg-wo0'], 0.4)
        self.assertAlmostEqual(species_f1(plantclef), 0.4)

    def test_old_plantclef_file_drops_a_false_zero(self):
        """Finished PlantCLEF files store F1 0 where recall is missing."""
        data = {
            'F1': [0.99, 0.0, 0.8, 0.0],
            'Recall': [0.99, float('nan'), 0.7, None],
            'F1-avg-wo0': 0.8 / 3,
        }
        self.assertAlmostEqual(species_f1(data), 0.8)

    def test_no_labelled_species_does_not_fall_back_to_zero(self):
        data = {
            'F1': [0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'Recall': [0.99, None, None, None, None, None, None],
            'F1-avg-wo0': 0.0,
        }
        self.assertIsNone(species_f1(data))
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as handle:
            json.dump(data, handle)
            path = handle.name
        try:
            self.assertIsNone(f1_of(path))
        finally:
            os.remove(path)

    def test_flight_cell_marks_a_short_draw_count(self):
        scores = {('ft', 'Arlesheim_1_1', 'k10', 1): 0.9, ('ft', 'Arlesheim_1_1', 'k10', 2): 1.0}
        self.assertEqual(fmt_flight(*flight_mean(scores, 'ft', 'Arlesheim_1_1', 'k10')), '0.950 (2/3)')
        scores[('ft', 'Arlesheim_1_1', 'k10', 3)] = 0.95
        self.assertEqual(fmt_flight(*flight_mean(scores, 'ft', 'Arlesheim_1_1', 'k10')), '0.950')


if __name__ == '__main__':
    unittest.main()
