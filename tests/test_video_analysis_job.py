import threading
import time
import unittest

from modules.video_analysis_job import VideoAnalysisJob


class VideoAnalysisJobTests(unittest.TestCase):
    def test_worker_state_persists_progress_and_completion(self):
        job = VideoAnalysisJob("video-key", expected_frames=4, fps=30)

        def worker(active_job):
            for frame in range(1, 5):
                active_job.update_progress(frame, 4, 2, 3, 5, 10)
                time.sleep(0.005)
            return {"complete": True, "cancelled": False, "result": {"frame_count": 4}}

        job.start(worker)
        job._thread.join(timeout=2)
        snapshot = job.snapshot()
        self.assertEqual(snapshot["status"], "completed")
        self.assertEqual(snapshot["frame_number"], 4)
        self.assertEqual(snapshot["progress"], 1.0)
        self.assertEqual(snapshot["current_vehicles"], 2)
        self.assertEqual(snapshot["unique_vehicles"], 3)
        self.assertEqual(snapshot["occupied_slots"], 5)

    def test_stop_request_reaches_worker_and_marks_cancelled(self):
        job = VideoAnalysisJob("stop-key", expected_frames=100, fps=30)
        started = threading.Event()

        def worker(active_job):
            started.set()
            active_job.stop_event.wait(timeout=2)
            return {"complete": False, "cancelled": active_job.stop_event.is_set()}

        job.start(worker)
        self.assertTrue(started.wait(timeout=1))
        job.request_stop()
        job._thread.join(timeout=2)
        self.assertEqual(job.snapshot()["status"], "cancelled")

    def test_worker_exception_is_available_to_the_ui(self):
        job = VideoAnalysisJob("error-key", expected_frames=1, fps=30)
        job.start(lambda _job: (_ for _ in ()).throw(RuntimeError("failure at frame 1")))
        job._thread.join(timeout=2)
        self.assertEqual(job.snapshot()["status"], "error")
        self.assertIn("frame 1", job.snapshot()["error"])


if __name__ == "__main__":
    unittest.main()
