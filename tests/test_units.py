import unittest

from sensor_calib.units import convert


class TestTemperature(unittest.TestCase):
    def test_freezing_and_boiling(self):
        self.assertAlmostEqual(convert(0, "C", "F"), 32.0)
        self.assertAlmostEqual(convert(100, "C", "F"), 212.0)
        self.assertAlmostEqual(convert(0, "C", "K"), 273.15)
        self.assertAlmostEqual(convert(-40, "C", "F"), -40.0)

    def test_round_trips(self):
        for value in (-40.0, 0.0, 25.0, 36.6, 100.0):
            self.assertAlmostEqual(convert(convert(value, "C", "F"), "F", "C"), value, places=9)
            self.assertAlmostEqual(convert(convert(value, "C", "K"), "K", "C"), value, places=9)
            self.assertAlmostEqual(convert(convert(value, "F", "K"), "K", "F"), value, places=9)


class TestPressure(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(convert(101325, "Pa", "kPa"), 101.325)
        self.assertAlmostEqual(convert(1013.25, "hPa", "Pa"), 101325.0)
        self.assertAlmostEqual(convert(1, "kPa", "hPa"), 10.0)

    def test_round_trips(self):
        for value in (0.0, 1.0, 101325.0):
            self.assertAlmostEqual(convert(convert(value, "Pa", "hPa"), "hPa", "Pa"), value, places=9)
            self.assertAlmostEqual(convert(convert(value, "Pa", "kPa"), "kPa", "Pa"), value, places=9)


class TestVoltage(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(convert(3300, "mV", "V"), 3.3)
        self.assertAlmostEqual(convert(5, "V", "mV"), 5000.0)

    def test_round_trip(self):
        self.assertAlmostEqual(convert(convert(1.65, "V", "mV"), "mV", "V"), 1.65, places=12)


class TestConcentration(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(convert(1, "%", "ppm"), 10000.0)
        self.assertAlmostEqual(convert(400, "ppm", "%"), 0.04)

    def test_round_trip(self):
        self.assertAlmostEqual(convert(convert(0.04, "%", "ppm"), "ppm", "%"), 0.04, places=12)


class TestErrors(unittest.TestCase):
    def test_incompatible_units(self):
        with self.assertRaises(ValueError):
            convert(1, "C", "Pa")

    def test_unknown_unit(self):
        with self.assertRaises(ValueError):
            convert(1, "C", "furlong")

    def test_aliases(self):
        self.assertAlmostEqual(convert(25, "celsius", "fahrenheit"), 77.0)
        self.assertAlmostEqual(convert(1000, "millivolts", "V"), 1.0)


if __name__ == "__main__":
    unittest.main()
