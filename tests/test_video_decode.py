"""Run with uv run python -m unittest discover -s tests -v."""

import importlib.util
import queue
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tongue_tracking.infer import (
    _frame_reader,
    _open_gpu_reader,
    _produce_batches,
    get_transform,
    infer_video,
    predict_batch,
)
from tongue_tracking.video_decode import TorchCodecReader, prepare_rgb, stack_context


class PreprocessingTests(unittest.TestCase):
    def test_gray_and_resize_match_training_preprocessing(self):
        rng = np.random.default_rng(72)
        rgb = rng.integers(0, 256, (3, 33, 51, 3), dtype=np.uint8)
        roi = {"x": 3, "y": 2, "w": 35, "h": 25}
        gray, prepared = prepare_rgb(
            torch.from_numpy(rgb).permute(0, 3, 1, 2), roi, (16, 24)
        )
        for i, frame in enumerate(rgb):
            expected = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)[2:27, 3:38]
            np.testing.assert_array_equal(gray[i].numpy(), expected)
            reference = get_transform(16, 24)(image=expected[:, :, None])["image"]
            # INTER_LINEAR's uint8 rounding differs from torch bilinear by <= 1.
            torch.testing.assert_close(
                prepared[i], reference, atol=1 / (255 * 0.226) + 1e-6, rtol=0
            )

    def test_context_padding_and_channel_order(self):
        tensors = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1)
        result = stack_context(tensors, torch.tensor([10, 11, 14]), 2, 10, 10, 15)
        black = -0.449 / 0.226
        expected = torch.tensor(
            [
                [black, black, 0, 1, 2],
                [black, 0, 1, 2, 3],
                [2, 3, 4, black, black],
            ]
        ).reshape(3, 5, 1, 1)
        torch.testing.assert_close(result, expected)

    def test_cpu_prediction_accepts_partial_tensor_batch(self):
        model = torch.nn.Conv2d(1, 1, 1)
        tensors = torch.zeros(3, 1, 8, 8)
        result = predict_batch(
            model, tensors, [(8, 8)] * 3, torch.device("cpu"), batch_size=4
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0][0].shape, (8, 8))

    def test_auto_falls_back_but_forced_decoder_fails(self):
        args = (
            Path("unused.mp4"),
            torch.device("cpu"),
            None,
            get_transform(32, 32),
            False,
            None,
        )
        self.assertIsNone(_open_gpu_reader("auto", *args))
        with self.assertRaisesRegex(RuntimeError, "requires a CUDA device"):
            _open_gpu_reader("torchcodec", *args)

    def test_missing_optional_dependency_falls_back(self):
        with patch(
            "tongue_tracking.infer.TorchCodecReader",
            side_effect=ModuleNotFoundError("torchcodec"),
        ):
            self.assertIsNone(
                _open_gpu_reader(
                    "auto",
                    Path("unused.mp4"),
                    torch.device("cuda"),
                    None,
                    get_transform(32, 32),
                    False,
                    None,
                )
            )

    def test_reader_failure_is_forwarded(self):
        def failing():
            yield [1]
            raise ValueError("decode failed")

        q = queue.Queue()
        _produce_batches(failing(), q, threading.Event())
        self.assertEqual(q.get(), [1])
        self.assertIsInstance(q.get(), ValueError)
        self.assertIsNone(q.get())


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for video fixture")
class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.video = Path(cls.directory.name) / "nonuniform.mp4"
        # Distinct grayscale levels make any frame-number shift unambiguous.
        frames = np.stack(
            [np.full((64, 96, 3), 15 + i * 11, np.uint8) for i in range(17)]
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "96x64",
                "-framerate",
                "500",
                "-i",
                "pipe:0",
                "-vf",
                "setpts=N/(500*TB)+floor(N/5)/(100*TB)",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
                "-enc_time_base",
                "1:10000",
                str(cls.video),
            ],
            input=frames.tobytes(),
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_cpu_context_reader_and_output(self):
        cap = cv2.VideoCapture(str(self.video))
        try:
            batches = list(
                _frame_reader(
                    cap, None, get_transform(32, 32), 4, context_frames=2, max_frames=7
                )
            )
        finally:
            cap.release()
        self.assertEqual([len(b) for b in batches], [4, 3])
        self.assertEqual(batches[0][0][2].shape, (5, 32, 32))
        output = Path(self.directory.name) / "cpu.npz"
        infer_video(
            torch.nn.Conv2d(1, 1, 1),
            self.video,
            None,
            get_transform(32, 32),
            torch.device("cpu"),
            0.5,
            None,
            masks_output=output,
            batch_size=4,
            end_frame=7,
            decoder="opencv",
        )
        with np.load(output) as data:
            np.testing.assert_array_equal(data["shape"], [7, 64, 96])

    def test_reader_exception_reaches_caller(self):
        # Raise inside the worker after one valid batch to exercise propagation.
        cap = cv2.VideoCapture(str(self.video))
        batch = next(_frame_reader(cap, None, get_transform(32, 32), 4))
        cap.release()

        def failing_after_batch(*args, **kwargs):
            yield batch
            raise ValueError("test failure")

        with (
            patch("tongue_tracking.infer._frame_reader", failing_after_batch),
            self.assertRaisesRegex(RuntimeError, "Video reader failed"),
        ):
            infer_video(
                torch.nn.Conv2d(1, 1, 1),
                self.video,
                None,
                get_transform(32, 32),
                torch.device("cpu"),
                0.5,
                None,
                decoder="opencv",
            )

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("torchcodec"),
        "CUDA/TorchCodec required",
    )
    def test_cuda_exact_indices_context_trim_and_subset(self):
        reader = TorchCodecReader(
            self.video, torch.device("cuda"), None, (32, 32), True, expected_frames=17
        )
        cap = cv2.VideoCapture(str(self.video))
        reference = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                reference.append(frame)
        finally:
            cap.release()
        for context, stride, start, count in [
            (0, 1, 3, 5),
            (0, 3, 3, 5),
            (2, 1, 3, 5),
            (2, 1, 14, 3),
        ]:
            batches = list(
                reader.batches(
                    4,
                    start_frame=start,
                    max_frames=count,
                    stride=stride,
                    context_frames=context,
                )
            )
            actual = np.concatenate([b.frames for b in batches])
            indices = list(range(start, min(17, start + count * stride), stride))
            np.testing.assert_allclose(
                actual, np.stack([reference[i] for i in indices]), atol=3
            )
            tensors = torch.cat([b.tensors for b in batches]).cpu()
            self.assertEqual(tensors.shape, (len(indices), 1 + 2 * context, 32, 32))
            for row, center in enumerate(indices):
                for channel, index in enumerate(
                    range(center - context, center + context + 1)
                ):
                    if index < start or index >= 17:
                        expected = torch.full((32, 32), -0.449 / 0.226)
                    else:
                        gray = cv2.cvtColor(reference[index], cv2.COLOR_BGR2GRAY)
                        expected = get_transform(32, 32)(image=gray[:, :, None])[
                            "image"
                        ][0]
                    torch.testing.assert_close(
                        tensors[row, channel], expected, atol=3 / (255 * 0.226), rtol=0
                    )

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("torchcodec"),
        "CUDA/TorchCodec required",
    )
    def test_cuda_dataset_export_and_parquet_indices(self):
        import pyarrow.parquet as pq

        output = Path(self.directory.name) / "gpu.parquet"
        export = Path(self.directory.name) / "export"
        model = torch.nn.Conv2d(1, 1, 1).cuda()
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(10)
        stats = infer_video(
            model,
            self.video,
            None,
            get_transform(32, 32),
            torch.device("cuda"),
            0.5,
            {"x": 10, "y": 8, "w": 32, "h": 32},
            masks_output=output,
            export_dataset_dir=export,
            batch_size=4,
            start_frame=3,
            end_frame=8,
            decoder="torchcodec",
        )
        self.assertEqual(stats["frames"], 5)
        self.assertEqual(
            pq.read_table(output)["frame_index"].to_pylist(), list(range(3, 8))
        )
        self.assertEqual(len(list((export / "JPEGImages").glob("*.jpg"))), 5)


if __name__ == "__main__":
    unittest.main()
