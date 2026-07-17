import argparse
import unittest

from utils.LISA_4C.defaults import add_bool_argument, parse_rgb_indices


class DefaultsTest(unittest.TestCase):
    def test_parse_rgb_indices(self):
        self.assertEqual(parse_rgb_indices("1,2,3"), (1, 2, 3))
        self.assertEqual(parse_rgb_indices([0, 1, 2]), (0, 1, 2))

    def test_rgb_indices_must_be_distinct(self):
        with self.assertRaises(ValueError):
            parse_rgb_indices("0,0,2")

    def test_boolean_option_can_be_explicitly_disabled(self):
        parser = argparse.ArgumentParser()
        add_bool_argument(parser, "auto_resume", default=True, help="resume")
        self.assertTrue(parser.parse_args([]).auto_resume)
        self.assertFalse(parser.parse_args(["--no-auto-resume"]).auto_resume)


if __name__ == "__main__":
    unittest.main()
