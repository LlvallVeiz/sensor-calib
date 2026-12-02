import csv
import json
import os
import tempfile
import unittest

from sensor_calib.calibration import CalibrationProfile, LinearCalibration
from sensor_calib.cli import main, run_demo
from sensor_calib.io_csv import read_readings, read_reference_pairs, write_calibrated


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def write_csv(self, name, text):
        p = self.path(name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
        return p


class TestCsvRoundTrip(TempDirTestCase):
    def test_read_write_round_trip(self):
        src = self.write_csv("in.csv",
                             "timestamp,raw,temp\n"
                             "2026-12-02T09:00:00,100,25.0\n"
                             "2026-12-02T09:01:00,200,26.0\n")
        rows = read_readings(src)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["raw"], 100.0)
        self.assertEqual(rows[1]["temp"], 26.0)

        out = self.path("out.csv")
        write_calibrated(out, [{**r, "calibrated": r["raw"] * 0.5} for r in rows])
        with open(out, newline="", encoding="utf-8") as fh:
            written = list(csv.DictReader(fh))
        self.assertEqual(len(written), 2)
        self.assertEqual(float(written[0]["calibrated"]), 50.0)
        self.assertEqual(float(written[1]["calibrated"]), 100.0)
        self.assertEqual(written[0]["timestamp"], "2026-12-02T09:00:00")

    def test_missing_temp_column_ok(self):
        src = self.write_csv("in.csv", "timestamp,raw\nt0,42\n")
        rows = read_readings(src)
        self.assertIsNone(rows[0]["temp"])

    def test_missing_raw_column_rejected(self):
        src = self.write_csv("bad.csv", "timestamp,value\nt0,1\n")
        with self.assertRaises(ValueError):
            read_readings(src)

    def test_reference_pairs(self):
        src = self.write_csv("refs.csv", "raw,ref\n0,2\n10,7\n20,12\n")
        xs, ys = read_reference_pairs(src)
        self.assertEqual(xs, [0.0, 10.0, 20.0])
        self.assertEqual(ys, [2.0, 7.0, 12.0])


class TestProfileJson(TempDirTestCase):
    def test_save_load_round_trip(self):
        cal = LinearCalibration.fit([0, 100, 200], [2, 52, 102])
        profile = CalibrationProfile.from_linear(cal, units="degC")
        profile.temp_alpha = 0.0002
        p = self.path("profile.json")
        profile.save(p)
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["model"], "linear")
        loaded = CalibrationProfile.load(p)
        self.assertAlmostEqual(loaded.apply(100), 52.0)
        self.assertAlmostEqual(loaded.temp_alpha, 0.0002)


class TestCliSmoke(TempDirTestCase):
    def test_calibrate_then_apply(self):
        profile = self.path("profile.json")
        rc = main(["calibrate", "--pairs", "0:2,100:52,200:102",
                   "--model", "linear", "--out", profile])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(profile))

        src = self.write_csv("readings.csv",
                             "timestamp,raw,temp\nt0,100,25\nt1,200,25\n")
        out = self.path("calibrated.csv")
        rc = main(["apply", "--profile", profile, "--input", src, "--output", out])
        self.assertEqual(rc, 0)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertAlmostEqual(float(rows[0]["calibrated"]), 52.0)
        self.assertAlmostEqual(float(rows[1]["calibrated"]), 102.0)

    def test_calibrate_two_point_auto(self):
        profile = self.path("p.json")
        rc = main(["calibrate", "--pairs", "100:0,900:80", "--out", profile])
        self.assertEqual(rc, 0)
        loaded = CalibrationProfile.load(profile)
        self.assertEqual(loaded.model, "two_point")
        self.assertAlmostEqual(loaded.apply(500), 40.0)

    def test_filter_command(self):
        src = self.write_csv("in.csv",
                             "timestamp,raw\nt0,1\nt1,1\nt2,100\nt3,1\nt4,1\n")
        out = self.path("out.csv")
        rc = main(["filter", "--input", src, "--output", out,
                   "--type", "median", "--window", "3"])
        self.assertEqual(rc, 0)
        rows = read_readings(out)
        self.assertEqual([r["raw"] for r in rows], [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_apply_with_hampel_filter(self):
        profile = self.path("profile.json")
        main(["calibrate", "--pairs", "0:0,100:100", "--out", profile])
        src = self.write_csv("in.csv",
                             "timestamp,raw\n"
                             + "".join(f"t{i},{v}\n" for i, v in
                                       enumerate([10, 10, 10, 500, 10, 10, 10])))
        out = self.path("out.csv")
        rc = main(["apply", "--profile", profile, "--input", src,
                   "--output", out, "--filter", "hampel", "--window", "7"])
        self.assertEqual(rc, 0)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertAlmostEqual(float(rows[3]["calibrated"]), 10.0)

    def test_convert_command(self):
        rc = main(["convert", "100", "C", "F"])
        self.assertEqual(rc, 0)

    def test_demo_command_and_results(self):
        rc = main(["demo", "--seed", "7"])
        self.assertEqual(rc, 0)
        r = run_demo(seed=7)
        self.assertAlmostEqual(r["fitted_slope"], 0.5, places=2)
        self.assertAlmostEqual(r["fitted_intercept"], 2.0, places=1)
        self.assertLess(r["rmse_after"], r["rmse_before"])
        self.assertLess(r["rmse_after"], 0.2)


if __name__ == "__main__":
    unittest.main()
