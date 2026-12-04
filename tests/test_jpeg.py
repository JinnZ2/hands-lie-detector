"""JPEG decoder (attention/jpeg.py) against reference decodes. Stdlib only.

Fixtures in tests/fixtures/jpeg/ are constructed frames (no photographs). Each
<name>.jpg has <name>.ref.ppm: the same file decoded by an outside reference
decoder (named in MANIFEST.json, with its version), EXIF orientation applied.
The gate is a declared tolerance on every channel of every pixel; MANIFEST.json
states it, and this file reads it from there so the number cannot drift.
"""

import hashlib
import json
import os
import struct
import tempfile
import unittest

from hands_lie_detector.attention import image as I
from hands_lie_detector.attention import jpeg as J

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "jpeg")


def _read(name):
    with open(os.path.join(FIX, name), "rb") as fh:
        return fh.read()


MAN = json.loads(_read("MANIFEST.json"))
TOL = MAN["tolerance_max_abs_per_channel"]
DECODED = sorted(k for k, v in MAN["files"].items() if "expect" not in v)


class FixturesAreWhatTheManifestSays(unittest.TestCase):

    def test_hashes(self):
        for name, v in MAN["files"].items():
            self.assertEqual(hashlib.sha256(_read(name + ".jpg")).hexdigest(), v["jpg_sha256"], name)
            if "ref_sha256" in v:
                self.assertEqual(hashlib.sha256(_read(name + ".ref.ppm")).hexdigest(),
                                 v["ref_sha256"], name)

    def test_reference_decoder_is_named(self):
        self.assertIn("libjpeg", MAN["reference_decoder"])
        self.assertEqual(TOL, 0)


class MatchesReference(unittest.TestCase):

    def test_every_fixture_within_tolerance(self):
        self.assertGreaterEqual(len(DECODED), 8)
        for name in DECODED:
            w, h, rgb, extra = J.decode_jpeg(_read(name + ".jpg"))
            rw, rh, ref, _ = I.decode_ppm(_read(name + ".ref.ppm"))
            self.assertEqual((w, h), (rw, rh), name)
            worst = max(max(abs(a - b) for a, b in zip(p, q)) for p, q in zip(rgb, ref))
            self.assertLessEqual(worst, TOL, name)

    def test_the_gate_can_fail(self):
        """A decode off by TOL+1 on one channel is outside tolerance: the check is not vacuous."""
        name = "ycc444_baseline"
        w, h, rgb, _ = J.decode_jpeg(_read(name + ".jpg"))
        _, _, ref, _ = I.decode_ppm(_read(name + ".ref.ppm"))
        shifted = [(min(255, r + TOL + 1), g, b) for r, g, b in rgb]
        worst = max(max(abs(a - b) for a, b in zip(p, q)) for p, q in zip(shifted, ref))
        self.assertGreater(worst, TOL)

    def test_paths_exercised(self):
        seen = {n: J.decode_jpeg(_read(n + ".jpg"))[3] for n in DECODED}
        procs = {e["jpeg_process"] for e in seen.values()}
        self.assertEqual(procs, {"baseline/sequential", "progressive"})
        self.assertTrue(any(e["jpeg_restart_interval"] for e in seen.values()))
        ups = {e["jpeg_chroma_upsampling"] for e in seen.values()}
        self.assertIn("triangular 2x2 (libjpeg fancy)", ups)
        self.assertIn("triangular 2x1 (libjpeg fancy)", ups)
        self.assertIn("gray", {e["jpeg_colour"] for e in seen.values()})

    def test_exif_orientation_applied_and_logged(self):
        w, h, _, e = J.decode_jpeg(_read("ycc420_exif_orient6.jpg"))
        self.assertEqual(e["jpeg_exif_orientation"], 6)
        self.assertTrue(e["jpeg_orientation_applied"])
        self.assertEqual((w, h), tuple(reversed(e["jpeg_stored_size"])))


class LoadIntegration(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _write(self, name, data):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def test_load_states_mode_and_hashes_the_file_as_supplied(self):
        data = _read("ycc420_progressive.jpg")
        f = I.load(self._write("a.jpg", data))
        self.assertEqual(f.input_mode, "decoded:JPEG")
        self.assertTrue(f.decoded)
        self.assertEqual(f.sha256, hashlib.sha256(data).hexdigest())
        for k in ("jpeg_process", "jpeg_chroma_upsampling", "jpeg_idct", "jpeg_colour"):
            self.assertIn(k, f.bounds)

    def test_refusals_name_the_alternative(self):
        data = _read("ycc444_baseline.jpg")
        cases = {
            "truncated.jpg": data[:len(data) // 2],
            "cmyk.jpg": _read("refused_cmyk.jpg"),
            # SOI + SOF9 (arithmetic) header for a 1x1 gray frame
            "arith.jpg": b"\xff\xd8\xff\xc9" + struct.pack(">HBHHB", 11, 8, 1, 1, 1) + b"\x01\x11\x00",
            # SOI + SOF0 with 12-bit precision
            "p12.jpg": b"\xff\xd8\xff\xc0" + struct.pack(">HBHHB", 11, 12, 1, 1, 1) + b"\x01\x11\x00",
        }
        expect = {"truncated.jpg": "truncated", "cmyk.jpg": "4 components",
                  "arith.jpg": "arithmetic", "p12.jpg": "8-bit"}
        for name, b in cases.items():
            with self.assertRaises(I.UnsupportedImage) as e:
                I.load(self._write(name, b))
            self.assertIn(expect[name], str(e.exception), name)
            self.assertIn("coordinates-only", str(e.exception), name)

    def test_heic_still_refused(self):
        with self.assertRaises(I.UnsupportedImage) as e:
            I.load(self._write("h.heic", b"\x00\x00\x00\x18ftypheic" + b"x" * 20))
        self.assertIn("HEIC", str(e.exception))


if __name__ == "__main__":
    unittest.main()
