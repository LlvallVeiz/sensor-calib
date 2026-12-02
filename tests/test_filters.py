import unittest

from sensor_calib.filters import (
    apply_filter,
    exponential_smoothing,
    hampel_filter,
    median_filter,
    moving_average,
)


class TestMovingAverage(unittest.TestCase):
    def test_known_case(self):
        # trailing window 3: [1, 1.5, 2, 3, 4]
        out = moving_average([1, 2, 3, 4, 5], window=3)
        self.assertEqual(out, [1.0, 1.5, 2.0, 3.0, 4.0])

    def test_window_one_is_identity(self):
        self.assertEqual(moving_average([3, 1, 4], window=1), [3.0, 1.0, 4.0])

    def test_constant_signal_unchanged(self):
        self.assertEqual(moving_average([7, 7, 7, 7], window=3), [7.0] * 4)

    def test_bad_window(self):
        with self.assertRaises(ValueError):
            moving_average([1, 2], window=0)


class TestMedianFilter(unittest.TestCase):
    def test_removes_impulse(self):
        out = median_filter([1, 1, 100, 1, 1], window=3)
        self.assertEqual(out, [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_known_case(self):
        # centered windows of 3: med(1,5)=3, med(1,5,2)=2, med(5,2,8)=5, med(2,8)=5
        self.assertEqual(median_filter([1, 5, 2, 8], window=3), [3.0, 2.0, 5.0, 5.0])

    def test_even_window_rejected(self):
        with self.assertRaises(ValueError):
            median_filter([1, 2, 3], window=2)


class TestExponentialSmoothing(unittest.TestCase):
    def test_known_case(self):
        # alpha=0.5: y = [0, 5, 7.5]
        self.assertEqual(exponential_smoothing([0, 10, 10], alpha=0.5), [0.0, 5.0, 7.5])

    def test_alpha_one_is_identity(self):
        self.assertEqual(exponential_smoothing([2, 9, 4], alpha=1.0), [2.0, 9.0, 4.0])

    def test_empty(self):
        self.assertEqual(exponential_smoothing([], alpha=0.3), [])

    def test_bad_alpha(self):
        with self.assertRaises(ValueError):
            exponential_smoothing([1], alpha=0)
        with self.assertRaises(ValueError):
            exponential_smoothing([1], alpha=1.5)


class TestHampel(unittest.TestCase):
    def test_flags_injected_spike(self):
        data = [10.0, 10.1, 9.9, 10.0, 50.0, 10.2, 9.8, 10.0, 10.1]
        filtered, flags = hampel_filter(data, window=7, k=3.0)
        self.assertTrue(flags[4])
        self.assertAlmostEqual(filtered[4], 10.0, places=6)
        self.assertEqual(sum(flags), 1)

    def test_clean_data_untouched(self):
        data = [5.0, 5.1, 4.9, 5.0, 5.2, 4.8, 5.0, 5.1]
        filtered, flags = hampel_filter(data, window=5, k=3.0)
        self.assertEqual(flags, [False] * len(data))
        self.assertEqual(filtered, data)

    def test_constant_with_one_spike_mad_zero(self):
        data = [3.0, 3.0, 3.0, 99.0, 3.0, 3.0, 3.0]
        filtered, flags = hampel_filter(data, window=7, k=3.0)
        self.assertTrue(flags[3])
        self.assertEqual(filtered[3], 3.0)


class TestApplyFilter(unittest.TestCase):
    def test_named_dispatch(self):
        out, flags = apply_filter("moving-average", [1, 2, 3], window=2)
        self.assertEqual(out, [1.0, 1.5, 2.5])
        self.assertIsNone(flags)

    def test_unknown_filter(self):
        with self.assertRaises(ValueError):
            apply_filter("kalman", [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
