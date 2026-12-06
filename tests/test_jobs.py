import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kaggle_connector.errors import KaggleJobError, KernelBusyError, KernelQueuedTimeout
from kaggle_connector.jobs import JobManager


class KernelSelectionTests(unittest.TestCase):
    def test_terminal_and_unknown_kernels_are_selectable(self):
        for status in (
            "kernelworkerstatus.complete",
            "kernelworkerstatus.error",
            "kernelworkerstatus.cancel_acknowledged",
            "kernelworkerstatus.cancelled",
            "unknown",
        ):
            with self.subTest(status=status):
                manager = JobManager()
                manager.get_status = Mock(return_value=status)

                selected = manager.select_available_kernel(["owner/kernel"])

                self.assertEqual(selected, "owner/kernel")
                self.assertEqual(manager.kernel_id, "owner/kernel")
                manager.get_status.assert_called_once_with("owner/kernel")

    def test_busy_kernels_are_skipped(self):
        manager = JobManager()
        manager.get_status = Mock(side_effect=[
            "kernelworkerstatus.queued",
            "kernelworkerstatus.running",
            "unknown",
        ])

        selected = manager.select_available_kernel(["owner/queued", "owner/running", "owner/new"])

        self.assertEqual(selected, "owner/new")
        self.assertEqual(manager.get_status.call_args_list, [
            call("owner/queued"),
            call("owner/running"),
            call("owner/new")
        ])

    def test_all_busy_kernels_raise(self):
        manager = JobManager()
        manager.get_status = Mock(side_effect=[
            "kernelworkerstatus.queued",
            "kernelworkerstatus.running",
        ])

        with self.assertRaises(KernelBusyError):
            manager.select_available_kernel(["owner/queued", "owner/running"])


class WaitUntilCompleteTests(unittest.TestCase):
    def test_transient_unknown_status_is_retried(self):
        manager = JobManager("owner/kernel")
        manager.get_status = Mock(side_effect=[
            "unknown",
            "kernelworkerstatus.queued",
            "kernelworkerstatus.running",
            "kernelworkerstatus.complete",
        ])
        clock = Mock(side_effect=[0, 15, 30, 45])
        sleep = Mock()

        status = manager.wait_until_complete(
            poll_interval_seconds=15,
            unknown_timeout_seconds=60,
            sleep=sleep,
            clock=clock
        )

        self.assertEqual(status, "complete")
        self.assertEqual(sleep.call_args_list, [call(15), call(15), call(15)])

    def test_persistent_unknown_status_times_out(self):
        manager = JobManager("owner/kernel")
        manager.get_status = Mock(return_value="unknown")
        clock = Mock(side_effect=[0, 61])

        with self.assertRaisesRegex(KaggleJobError, "remained unknown"):
            manager.wait_until_complete(
                unknown_timeout_seconds=60,
                sleep=Mock(),
                clock=clock
            )

    def test_queued_timeout_is_raised(self):
        manager = JobManager("owner/kernel")
        manager.get_status = Mock(return_value="kernelworkerstatus.queued")
        clock = Mock(side_effect=[0, 301])
        sleep = Mock()

        with self.assertRaises(KernelQueuedTimeout):
            manager.wait_until_complete(
                queued_timeout_seconds=300,
                sleep=sleep,
                clock=clock
            )

        sleep.assert_called_once_with(15)

    def test_running_status_is_not_queue_timed_out(self):
        manager = JobManager("owner/kernel")
        manager.get_status = Mock(side_effect=[
            "kernelworkerstatus.queued",
            "kernelworkerstatus.running",
            "kernelworkerstatus.complete",
        ])
        clock = Mock(side_effect=[0, 1000, 1001])
        sleep = Mock()

        status = manager.wait_until_complete(
            queued_timeout_seconds=300,
            sleep=sleep,
            clock=clock
        )

        self.assertEqual(status, "complete")
        self.assertEqual(sleep.call_args_list, [call(15), call(15)])


class RunPythonTests(unittest.TestCase):
    def test_queue_timeout_cancels_and_redeploys_same_kernel(self):
        manager = JobManager()
        deployed_sources = []

        def fake_deploy(kernel_path, **kwargs):
            self.assertFalse(kwargs["wait"])
            deployed_sources.append((Path(kernel_path) / "runner.py").read_text(encoding="utf-8"))
            return True

        def fake_download(output_file, dest_dir):
            output_path = Path(dest_dir) / output_file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"result bytes")
            return output_path

        with patch.object(manager, "select_available_kernel", return_value="owner/kernel") as select, \
                patch.object(manager, "create_metadata"), \
                patch.object(manager, "deploy", side_effect=fake_deploy), \
                patch.object(manager, "wait_until_complete", side_effect=[
                    KernelQueuedTimeout("queue timeout"), "complete"
                ]) as wait, \
                patch.object(manager, "cancel", return_value=True) as cancel, \
                patch.object(manager, "download_output", side_effect=fake_download):
            result = manager.run_python(
                "print('hello')",
                kernel_ids=["owner/kernel"],
                output_file="result.bin",
                poll_interval_seconds=1
            )

        self.assertEqual(result, b"result bytes")
        self.assertEqual(deployed_sources, ["print('hello')", "print('hello')"])
        select.assert_called_once_with(["owner/kernel"])
        self.assertEqual(wait.call_count, 2)
        cancel.assert_called_once_with()
        self.assertEqual(manager.kernel_id, "owner/kernel")


if __name__ == "__main__":
    unittest.main()
