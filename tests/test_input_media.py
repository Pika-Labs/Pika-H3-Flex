# SPDX-License-Identifier: Apache-2.0
"""CPU checks of input orientation (EXIF, video display matrix) and of the default aspect ratio.

    PYTHONPATH=src python -m unittest tests.test_input_media -v
"""
import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
from PIL import Image
import yaml

from pika_h3 import pipeline
from pika_h3.cli import parser
from pika_h3.core import conditioning
from pika_h3.core.media import decode_video_reference, load_image

TABLE = yaml.safe_load((Path(pipeline.__file__).parent / "core" / "buckets.yaml").read_text())
RED, BLUE = (255, 0, 0), (0, 0, 255)
# Display matrices (a, b, c, d) of a clip shown rotated clockwise by the key.
CLOCKWISE = {0: (1, 0, 0, 1), 90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), 270: (0, -1, 1, 0)}


def half_red():
    """64x32 with a red left half and a blue right half."""
    pixels = np.empty((32, 64, 3), np.uint8)
    pixels[:, :32], pixels[:, 32:] = RED, BLUE
    return pixels


def write_video(path, clockwise):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "yuv420p"
        for _ in range(48):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(half_red(), format="rgb24")))
        out.mux(stream.encode())
    data = bytearray(path.read_bytes())
    # version-0 tkhd: the matrix follows 40 bytes of fields after the box type and version/flags
    at = data.index(b"tkhd") + 4 + 40
    a, b, c, d = (v * 65536 for v in CLOCKWISE[clockwise])
    data[at:at + 36] = struct.pack(">9i", a, b, 0, c, d, 0, 0, 0, 1 << 30)
    path.write_bytes(data)


class InputMedia(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def assertColor(self, pixel, color):
        self.assertLess(np.abs(np.asarray(pixel, int) - color).max(), 40)

    def photo(self, name, size, orientation=None):
        exif = Image.Exif()
        if orientation:
            exif[0x0112] = orientation
        Image.new("RGB", size, RED).save(self.dir / name, exif=exif)
        return self.dir / name

    def test_image_uses_exif_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # shown rotated 90 degrees clockwise
        path = self.dir / "phone.png"
        Image.fromarray(half_red()).save(path, exif=exif)
        for image in (load_image(path), conditioning.Reference.from_spec(f"image:{path}").image):
            self.assertEqual((image.mode, image.size), ("RGB", (32, 64)))
            self.assertColor(image.getpixel((16, 8)), RED)
            self.assertColor(image.getpixel((16, 56)), BLUE)

    def test_image_without_exif_is_unchanged(self):
        path = self.dir / "plain.png"
        Image.fromarray(half_red()).save(path)
        self.assertTrue(np.array_equal(np.asarray(load_image(path)), half_red()))

    def test_video_uses_display_matrix(self):
        # clockwise rotation -> frame shape and the (row, column) where the red half is shown
        expected = {0: ((32, 64), (16, 8)), 90: ((64, 32), (8, 16)), 180: ((32, 64), (16, 56)), 270: ((64, 32), (56, 16))}
        for clockwise, (shape, red) in expected.items():
            with self.subTest(clockwise=clockwise):
                path = self.dir / f"{clockwise}.mp4"
                write_video(path, clockwise)
                frames, fps, _ = decode_video_reference(path)
                self.assertEqual((frames.shape, fps), ((48, *shape, 3), 24.0))
                self.assertColor(frames[0][red], RED)
                self.assertColor(frames[0][shape[0] - 1 - red[0], shape[1] - 1 - red[1]], BLUE)

    def test_closest_aspect(self):
        cases = {(1920, 1080): "16:9", (1080, 1920): "9:16", (1024, 1024): "1:1", (4032, 3024): "4:3",
                 (3024, 4032): "3:4", (5000, 1000): "21:9", (1000, 5000): "9:21"}
        for tier in ("p480", "p768"):
            for size, aspect in cases.items():
                self.assertEqual(pipeline.closest_aspect(TABLE["aspects"], TABLE["tiers"][tier], *size), aspect, (tier, size))
            for aspect, canvas in zip(TABLE["aspects"], TABLE["tiers"][tier]):
                self.assertEqual(pipeline.closest_aspect(TABLE["aspects"], TABLE["tiers"][tier], *canvas), aspect)

    def request(self, *argv):
        """The conditioning request ``generate`` builds from CLI arguments, stopping before any download."""
        args = parser().parse_args([*argv, "--prompt", "x", "--resolution", "480p", "--revision", "0" * 40, "--output", str(self.dir / "o.mp4")])
        captured, make_request = {}, conditioning.Request

        def build(**kwargs):
            captured.update(kwargs)
            return make_request(**kwargs)

        class Stop(Exception):
            pass

        with mock.patch("pika_h3.runtime.validate_runtime"), mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch.object(conditioning, "Request", build), mock.patch.object(pipeline, "resolve_assets", side_effect=Stop), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Stop):
            pipeline.generate(args)
        return captured

    def test_generate_canvas(self):
        portrait = str(self.photo("portrait.jpg", (108, 192)))
        landscape = str(self.photo("landscape.jpg", (192, 108)))
        phone = str(self.photo("phone.jpg", (192, 108), orientation=6))  # displayed as a portrait
        cases = [
            (["--task", "t2va"], (832, 480)),
            (["--task", "ref2va", "--ref", f"image:{portrait}"], (832, 480)),
            (["--task", "i2va", "--first-image", portrait], (480, 832)),
            (["--task", "i2va", "--first-image", phone], (480, 832)),
            (["--task", "i2va", "--first-image", landscape], (832, 480)),
            (["--task", "l2va", "--last-image", portrait], (480, 832)),
            (["--task", "fl2va", "--first-image", portrait, "--last-image", landscape], (480, 832)),
            (["--task", "i2va", "--first-image", portrait, "--aspect", "16:9"], (832, 480)),
        ]
        for argv, canvas in cases:
            with self.subTest(argv=argv):
                request = self.request(*argv)
                self.assertEqual((request["width"], request["height"]), canvas)


if __name__ == "__main__":
    unittest.main()
