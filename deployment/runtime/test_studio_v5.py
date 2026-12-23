import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from control_studio_v5 import CONFIG_DIR, ControlStudioV5, DemoCamera
from studio_v5_recording import CAN_IDS, VIEWS, audit, metadata, new_episode, record
from studio_v5_robot import home_motion, limits_deg, motion_plan


class Clock:
    def __init__(self):
        self.now = 100.
        self.cancelled = False

    def monotonic(self):
        return self.now

    def wait(self, delay):
        self.now += delay
        return self.cancelled

    def is_set(self):
        return self.cancelled


class RobotDouble:
    def __init__(self, current_trip=False, stale=False, cancel=None):
        self.q = np.array([.8, 0., 0., 0., 0., 0.])
        self.commands = []
        self.stops = 0
        self.current_trip = current_trip
        self.stale = stale
        self.cancel = cancel

    def read(self):
        return dict(joint_ok=not (self.stale and self.commands), status_ok=True, sdk_joint_ok=True,
                    fault=None, enabled=True, drivers_fresh=True, j2_current_a=3 if
                    self.current_trip and self.commands else .2, speed_rad_s=[0.] * 6,
                    q_deg=self.q.tolist(), sdk_q_deg=self.q.tolist(), ctrl_mode=1, motion_status=0)

    def command(self, q, pct):
        self.commands.append((q.copy(), pct))
        self.q = q
        if self.cancel:
            self.cancel.cancelled = True

    def stop(self):
        self.stops += 1


class TestHoming(unittest.TestCase):
    def setUp(self):
        self.hardware = json.loads((CONFIG_DIR / "piper_h_hardware.json").read_text())
        self.settings = json.loads((CONFIG_DIR / "studio_v5.json").read_text())["home"]

    def enable_path(self):
        self.hardware["safety"] = dict.fromkeys(self.hardware["safety"], True)
        self.settings.update(path_verified=True, feedback_verified=True, j2_max_current_a=1.,
                             waypoints_deg=[[.8, 0, 0, 0, 0, 0], [0]*6])

    def test_default_has_no_motion(self):
        robot = RobotDouble()
        with self.assertRaisesRegex(ValueError, "未启用"):
            home_motion(robot, self.hardware, self.settings, threading.Event(), print)
        self.assertEqual(robot.commands, [])

    def test_homing_sends_bounded_monotonic_setpoints(self):
        self.enable_path()
        robot = RobotDouble()
        clock = Clock()
        with patch("studio_v5_robot.time.monotonic", clock.monotonic):
            home_motion(robot, self.hardware, self.settings, clock, lambda _: None)
        self.assertGreater(len(robot.commands), 5)
        targets = [q[0] for q, _ in robot.commands]
        self.assertEqual(targets[-1], 0.)
        self.assertTrue(all(0 <= a - b <= 3 * .05 for a, b in zip(targets, targets[1:])))
        self.assertEqual(robot.stops, 0)

    def test_bad_start_and_invalid_waypoint_never_send(self):
        self.enable_path()
        robot = RobotDouble()
        robot.q[0] = 2
        with self.assertRaisesRegex(ValueError, "起始范围"):
            home_motion(robot, self.hardware, self.settings, threading.Event(), print)
        self.settings["waypoints_deg"].insert(1, [0, -5, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "J2"):
            motion_plan(self.hardware, self.settings)
        self.assertEqual(robot.commands, [])

    def test_current_loss_and_cancel_stop_once_without_further_motion(self):
        self.enable_path()
        for cause in ("current_trip", "stale", "cancel"):
            with self.subTest(cause=cause):
                clock = Clock()
                robot = RobotDouble(**{cause: clock if cause == "cancel" else True})
                with patch("studio_v5_robot.time.monotonic", clock.monotonic):
                    with self.assertRaises(RuntimeError):
                        home_motion(robot, self.hardware, self.settings, clock, lambda _: None)
                self.assertEqual(len(robot.commands), 1)
                self.assertEqual(robot.stops, 1)

    def test_zero_requires_contiguous_fresh_samples_and_rechecks_pose(self):
        studio = ControlStudioV5.__new__(ControlStudioV5)
        studio.operation = None
        studio.verifying = True
        studio.verified = False
        studio.zero_since = studio.zero_stamp = None
        studio.set_status = lambda _: None
        robot = RobotDouble()
        robot.q[:] = 0
        sample = robot.read()
        for tick in range(14):
            stamp = 10 + tick * .05
            studio.update_zero(dict(sample, stamps=dict.fromkeys(CAN_IDS, stamp)))
            if tick < 10:
                self.assertFalse(studio.verified)
        self.assertTrue(studio.verified)
        studio.update_zero(dict(sample, joint_ok=False))
        self.assertFalse(studio.verified)


class TestRecording(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = new_episode(Path(temp.name), "red", True, {"q_deg": [0]*6},
                                  dict(zip(VIEWS, (0, 1))))
        limits = json.loads((CONFIG_DIR / "piper_h_hardware.json").read_text())
        self.bounds = limits_deg(limits)

    def studio_review(self):
        studio = ControlStudioV5.__new__(ControlStudioV5)
        studio.operation = None
        studio.closing = False
        studio.episode = self.folder
        studio.set_status = lambda _: None
        studio.refresh_table = lambda: None
        return studio

    def capture(self, failure=None, no_activity=False):
        clock = Clock()
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        def read_robot():
            i = round((clock.now - 100) * 20)
            amount = 0. if no_activity else max(0., min(10., i - 12, 44 - i))
            q = [amount, 2*amount, -2*amount, 0., 0., 0.]
            width = .003 * amount
            stamps = dict.fromkeys(CAN_IDS, clock.now)
            if 20 <= i < 23 and failure == "feedback":
                stamps["2A5"] -= .3
                q[1] = -2.
                width = -.001
            if i >= 60:
                clock.cancelled = True
            return dict(q_deg=q, width_m=width, stamps=stamps, issues=[])

        def read_images():
            i = round((clock.now - 100) * 20)
            external = None if i == 21 and failure == "camera" else image
            return [(image, clock.now), (external, clock.now)]

        with patch("studio_v5_recording.time.monotonic", clock.monotonic):
            record(self.folder, read_robot, read_images, clock)
        self.assertEqual(metadata(self.folder)["status"], "pending")

    def test_clean_capture_has_one_window_and_retains_raw(self):
        self.capture()
        report = audit(self.folder, self.bounds)
        self.assertTrue(report["passed"], report["issues"])
        self.assertGreater(report["window_ticks"][0], 0)
        self.assertLess(report["window_frames"], report["raw_frames"])
        self.assertTrue((self.folder / "wrist/000000.jpg").is_file())
        self.assertNotIn("subtask", (self.folder / "window.csv").read_text())
        with patch("control_studio_v5.messagebox.askyesno") as prompt:
            self.studio_review().complete_job("audit", report, None)
            prompt.assert_not_called()
        self.assertEqual(metadata(self.folder)["status"], "passed")

    def test_joint_gripper_and_packet_faults_can_be_retained_for_review(self):
        self.capture(failure="feedback")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            report = audit(self.folder, self.bounds)
        self.assertFalse(report["passed"])
        self.assertTrue({"JOINT_LIMIT", "GRIPPER_RANGE", "CAN_GAP"} <= {x["code"] for x in report["issues"]})
        self.assertIn("J2", output.getvalue())
        with patch("control_studio_v5.messagebox.askyesno", return_value=True) as prompt:
            self.studio_review().complete_job("audit", report, None)
            prompt.assert_called_once()
        self.assertEqual(metadata(self.folder)["status"], "review")

    def test_camera_loss_and_corruption_are_reported(self):
        self.capture(failure="camera")
        (self.folder / "wrist/000022.jpg").write_bytes(b"not an image")
        with contextlib.redirect_stdout(io.StringIO()):
            report = audit(self.folder, self.bounds)
        self.assertFalse(report["passed"])
        self.assertTrue({21, 22} <= {x["tick"] for x in report["issues"] if x["code"] == "IMAGE_FORMAT_OR_LOSS"})

    def test_stationary_capture_does_not_produce_valid_window(self):
        self.capture(no_activity=True)
        with contextlib.redirect_stdout(io.StringIO()):
            report = audit(self.folder, self.bounds)
        self.assertFalse(report["passed"])
        self.assertIsNone(report["window_ticks"])
        self.assertEqual(report["window_frames"], 0)
        self.assertFalse((self.folder / "window.csv").exists())
        with patch("control_studio_v5.messagebox.askyesno", return_value=False):
            self.studio_review().complete_job("audit", report, None)
        self.assertFalse(self.folder.exists())

    def test_first_confirmation_can_discard_without_audit(self):
        with patch("control_studio_v5.messagebox.askyesno", return_value=False):
            self.studio_review().review(self.folder)
        self.assertFalse(self.folder.exists())

    def test_demo_previews_distinct_at_default_camera_indices(self):
        config = json.loads((CONFIG_DIR / "studio_v5.json").read_text())
        frames = []
        for view in VIEWS:
            camera = DemoCamera(view)
            camera.start(config[f"{view}_camera"])
            frame, _ = camera.snapshot()
            frames.append(frame)
        self.assertFalse(np.array_equal(frames[0][0, 0], frames[1][0, 0]))


if __name__ == "__main__":
    unittest.main()
