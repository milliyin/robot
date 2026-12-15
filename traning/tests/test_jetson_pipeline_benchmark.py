import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml.jetson_pipeline_benchmark import process_rss_mb


class JetsonPipelineBenchmarkTest(unittest.TestCase):
    def test_process_rss_reads_proc_status_format(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            status = Path(temporary_directory) / "status"
            status.write_text("Name:\ttest\nVmRSS:\t2048 kB\n", encoding="utf-8")
            real_path = Path

            def path_factory(value):
                if value == "/proc/self/status":
                    return status
                return real_path(value)

            with mock.patch(
                "ml.jetson_pipeline_benchmark.Path", side_effect=path_factory
            ):
                rss = process_rss_mb()

        self.assertEqual(rss, 2.0)


if __name__ == "__main__":
    unittest.main()
