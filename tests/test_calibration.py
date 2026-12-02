import math
import unittest

from sensor_calib.calibration import (
    CalibrationProfile,
    LinearCalibration,
    QuadraticCalibration,
    TwoPointCalibration,
    solve_linear_system,
    temperature_compensate,
)


class TestTwoPoint(unittest.TestCase):
    def test_exact_through_both_points(self):
        cal = TwoPointCalibration.from_points(100, 0.0, 900, 80.0)
        # gain = 80/800 = 0.1, offset = -10
        self.assertAlmostEqual(cal.gain, 0.1)
        self.assertAlmostEqual(cal.offset, -10.0)
        self.assertAlmostEqual(cal.apply(100), 0.0)
        self.assertAlmostEqual(cal.apply(900), 80.0)
        self.assertAlmostEqual(cal.apply(500), 40.0)

    def test_inverse_round_trip(self):
        cal = TwoPointCalibration.from_points(0, -40.0, 1023, 125.0)
        for raw in (0, 250, 511.5, 1023):
            self.assertAlmostEqual(cal.invert(cal.apply(raw)), raw, places=9)

    def test_same_x_rejected(self):
        with self.assertRaises(ValueError):
            TwoPointCalibration.from_points(5, 1, 5, 2)


class TestLinearRegression(unittest.TestCase):
    def test_recovers_known_slope_intercept_perfect_data(self):
        xs = [float(i) for i in range(20)]
        ys = [2.5 * x - 7.0 for x in xs]
        cal = LinearCalibration.fit(xs, ys)
        self.assertAlmostEqual(cal.slope, 2.5, places=9)
        self.assertAlmostEqual(cal.intercept, -7.0, places=9)
        self.assertAlmostEqual(cal.r_squared, 1.0, places=9)
        self.assertAlmostEqual(cal.residual_std_error, 0.0, places=9)

    def test_noisy_data_close_to_truth(self):
        # Deterministic pseudo-noise: alternating +-0.01 keeps OLS near truth.
        xs = [float(i) for i in range(50)]
        ys = [0.5 * x + 2.0 + (0.01 if i % 2 else -0.01) for i, x in enumerate(xs)]
        cal = LinearCalibration.fit(xs, ys)
        self.assertAlmostEqual(cal.slope, 0.5, places=3)
        self.assertAlmostEqual(cal.intercept, 2.0, places=2)
        self.assertGreater(cal.r_squared, 0.999)
        self.assertGreater(cal.residual_std_error, 0.0)

    def test_r_squared_known_case(self):
        # y = x with one point off: check R^2 < 1 and RSE > 0.
        cal = LinearCalibration.fit([0, 1, 2, 3], [0, 1, 2, 4])
        self.assertLess(cal.r_squared, 1.0)
        self.assertGreater(cal.r_squared, 0.9)
        self.assertGreater(cal.residual_std_error, 0.0)

    def test_inverse(self):
        cal = LinearCalibration.fit([0, 10], [5, 25])  # slope 2, intercept 5
        self.assertAlmostEqual(cal.apply(3), 11.0)
        self.assertAlmostEqual(cal.invert(11.0), 3.0)

    def test_identical_x_rejected(self):
        with self.assertRaises(ValueError):
            LinearCalibration.fit([1, 1, 1], [2, 3, 4])

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            LinearCalibration.fit([1], [2])


class TestQuadratic(unittest.TestCase):
    def test_recovers_known_coefficients(self):
        xs = [float(i) for i in range(-5, 6)]
        ys = [0.3 * x * x - 1.2 * x + 4.0 for x in xs]
        cal = QuadraticCalibration.fit(xs, ys)
        self.assertAlmostEqual(cal.a, 0.3, places=7)
        self.assertAlmostEqual(cal.b, -1.2, places=7)
        self.assertAlmostEqual(cal.c, 4.0, places=7)
        self.assertAlmostEqual(cal.r_squared, 1.0, places=9)

    def test_apply_and_invert(self):
        xs = [float(i) for i in range(0, 11)]
        ys = [0.1 * x * x + 2.0 * x + 1.0 for x in xs]
        cal = QuadraticCalibration.fit(xs, ys)
        self.assertAlmostEqual(cal.apply(5), 0.1 * 25 + 10 + 1)
        self.assertAlmostEqual(cal.invert(cal.apply(5)), 5.0, places=7)

    def test_invert_no_real_root(self):
        cal = QuadraticCalibration(a=1.0, b=0.0, c=10.0)  # y >= 10
        with self.assertRaises(ValueError):
            cal.invert(5.0)

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            QuadraticCalibration.fit([0, 1], [0, 1])


class TestGaussianElimination(unittest.TestCase):
    def test_solves_known_system(self):
        # 2x + y = 5 ; x + 3y = 10  -> x=1, y=3
        z = solve_linear_system([[2, 1], [1, 3]], [5, 10])
        self.assertAlmostEqual(z[0], 1.0)
        self.assertAlmostEqual(z[1], 3.0)

    def test_singular_rejected(self):
        with self.assertRaises(ValueError):
            solve_linear_system([[1, 2], [2, 4]], [3, 6])


class TestTemperatureCompensation(unittest.TestCase):
    def test_known_case(self):
        # 100 * (1 + 0.001 * (35 - 25)) = 101
        self.assertAlmostEqual(temperature_compensate(100.0, 35.0, 25.0, 0.001), 101.0)

    def test_at_reference_unchanged(self):
        self.assertAlmostEqual(temperature_compensate(57.3, 25.0, 25.0, 0.002), 57.3)

    def test_below_reference(self):
        # 100 * (1 + 0.001 * (15 - 25)) = 99
        self.assertAlmostEqual(temperature_compensate(100.0, 15.0, 25.0, 0.001), 99.0)


class TestProfile(unittest.TestCase):
    def test_linear_profile_apply_invert(self):
        cal = LinearCalibration.fit([0, 100], [0, 50])
        profile = CalibrationProfile.from_linear(cal, units="kPa")
        self.assertAlmostEqual(profile.apply(40), 20.0)
        self.assertAlmostEqual(profile.invert(20.0), 40.0)

    def test_profile_with_temp_compensation(self):
        cal = LinearCalibration.fit([0, 100], [0, 100])
        profile = CalibrationProfile.from_linear(cal)
        profile.temp_alpha = 0.001
        profile.temp_ref = 25.0
        self.assertAlmostEqual(profile.apply(100, temperature=35.0), 101.0)
        self.assertAlmostEqual(profile.apply(100), 100.0)  # no temp -> no correction

    def test_dict_round_trip(self):
        cal = QuadraticCalibration.fit([0, 1, 2, 3], [1, 2, 5, 10])  # x^2+1
        profile = CalibrationProfile.from_quadratic(cal, units="V")
        clone = CalibrationProfile.from_dict(profile.to_dict())
        self.assertAlmostEqual(clone.apply(3), profile.apply(3))
        self.assertEqual(clone.units, "V")


if __name__ == "__main__":
    unittest.main()
