import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kaggle_connector.batch import build_batch_source, decode_batch_results
from kaggle_connector.errors import KaggleJobError
from kaggle_connector.jobs import JobManager

WORKER = """
def initialize():
    return {"count": 0}
def process_item(state, item):
    state["count"] += 1
    return (str(state["count"]) + ":" + item["text"]).encode()
"""


class BatchTests(unittest.TestCase):
    def execute(self, source):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-c", source], cwd=directory, check=True, timeout=15)
            return (Path(directory) / "kaggle_batch_results.zip").read_bytes()

    def test_one_job_one_state_order_and_data_not_code(self):
        manager = JobManager()
        manager.run_python = Mock(side_effect=lambda source, **kw: self.execute(source))
        items = [{"text": "first"}, {"text": "'); raise RuntimeError('not code')"}]
        results, manifest = manager.run_batch(WORKER, items, max_attempts=1)
        self.assertEqual(results, [b"1:first", b"2:'); raise RuntimeError('not code')"])
        self.assertEqual([x["index"] for x in manifest["results"]], [0, 1])
        self.assertEqual(manager.run_python.call_count, 1)
        self.assertEqual(manager.run_python.call_args.kwargs["output_file"], "kaggle_batch_results.zip")

    def test_missing_and_corrupted_outputs_fail_closed(self):
        data = self.execute(build_batch_source(WORKER, [{"text": "test"}]))
        with self.assertRaises(KaggleJobError):
            decode_batch_results(data, 2)
        out = io.BytesIO()
        with ZipFile(io.BytesIO(data)) as original, ZipFile(out, "w") as modified:
            modified.writestr("manifest.json", original.read("manifest.json"))
            modified.writestr("result-0000.bin", b"wrong")
        with self.assertRaises(KaggleJobError):
            decode_batch_results(out.getvalue(), 1)

    def test_reject_invalid_or_oversized_input(self):
        manager = JobManager()
        manager.run_python = Mock()
        for inputs in ([], [None] * 129, [{"text": "x" * 900000}], [float("nan")]):
            with self.subTest(count=len(inputs)), self.assertRaises(ValueError):
                manager.run_batch(WORKER, inputs)
        manager.run_python.assert_not_called()

    def test_failed_worker_does_not_return_partial_results(self):
        worker = WORKER + "\ndef process_item(state, item):\n    if item == 2: raise ValueError('failed')\n    return b'ok'\n"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-c", build_batch_source(worker, [1, 2])], cwd=directory, capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            with self.assertRaises(KaggleJobError):
                decode_batch_results((Path(directory) / "kaggle_batch_results.zip").read_bytes(), 2)


if __name__ == "__main__":
    unittest.main()
