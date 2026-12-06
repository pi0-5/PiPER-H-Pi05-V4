import json
import time
import threading
import queue
import tkinter as tk

from tkinter import ttk
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from PIL import Image, ImageTk

from control_studio import ControlStudio

from pi05_real_v2 import (
    make_state,
    pack_observation,
    connect,
    predict,
)


class CameraWorker:

    def __init__(self):

        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        self.frame = None
        self.stamp = 0
        self.status = "OFFLINE"
        self.index = None

    def start(self, index):

        if self.thread and self.thread.is_alive():
            return False

        self.index = index
        self.stop_event.clear()

        with self.lock:
            self.frame = None
            self.stamp = 0

        self.status = "OPENING"

        self.thread = threading.Thread(
            target=self.run,
            daemon=True
        )

        self.thread.start()
        return True

    def run(self):

        cap = None

        try:

            cap = cv2.VideoCapture(
                self.index,
                cv2.CAP_V4L2
            )

            cap.set(
                cv2.CAP_PROP_FRAME_WIDTH, 640
            )

            cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT, 480
            )

            cap.set(
                cv2.CAP_PROP_FPS, 30
            )

            if not cap.isOpened():
                self.status = "OPEN FAILED"
                return

            while not self.stop_event.is_set():

                ok, frame = cap.read()

                if not ok:

                    self.status = "FRAME TIMEOUT"
                    time.sleep(0.1)
                    continue

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                with self.lock:
                    self.frame = rgb
                    self.stamp = time.monotonic()

                self.status = "LIVE"

        except Exception as e:

            self.status = str(e)

        finally:

            if cap is not None:
                cap.release()

            if self.stop_event.is_set():
                self.status = "OFFLINE"

    def snapshot(self):

        with self.lock:

            if self.frame is None:
                return None, 0

            return (
                self.frame.copy(),
                self.stamp
            )

    def stop(self):

        self.stop_event.set()

        with self.lock:
            self.frame = None
            self.stamp = 0

        self.status = "STOPPING"


class ControlStudioV3(ControlStudio):

    def __init__(self, root):

        self.wrist_worker = CameraWorker()
        self.external_worker = CameraWorker()

        self.results = queue.Queue()

        self.busy = False
        self.continuous = False
        self.client = None

        self.gripper_stamp = 0
        self.gripper_update = 0
        self.gripper_m = None

        self.next_inference = 0

        self.result_dir = (
            Path.home()
            / "PiPER_H_field_release"
            / "results"
            / "studio_v3"
        )

        self.result_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        config_path = (
            Path(__file__).resolve().parent.parent
            / "configs"
            / "piper_h_hardware.json"
        )

        config = json.loads(
            config_path.read_text()
        )

        self.hardware_limits = np.asarray(
            config["hardware_joint_limits_deg"],
            dtype=float
        )

        self.sdk_limits = np.degrees(
            np.asarray(
                config["sdk_joint_limits_rad"],
                dtype=float
            )
        )

        super().__init__(root)

        self.root.title(
            "PiPER H Control Studio V3.0"
        )

        header = self.root.pack_slaves()[0]

        for widget in header.winfo_children():

            if isinstance(widget, tk.Label):

                text = str(widget.cget("text"))

                if "V2.0" in text:

                    widget.config(
                        text="V3.0 / MOTION LOCKED"
                    )

        self.button(
            header,
            "AI / Pi0.5",
            self.open_ai,
            "#2563eb"
        ).pack(side="right", padx=15)

        self.build_ai_window()

        self.root.after(
            100, self.poll_results
        )

        self.log(
            "V3.0 AI inference module ready."
        )

    def start_camera(self):

        try:

            index = int(
                self.camera_index.get()
            )

            if self.external_worker.thread:

                if (
                    self.external_worker.thread.is_alive()
                    and self.external_worker.index == index
                ):
                    raise ValueError(
                        "Camera already used as external"
                    )

            if not self.wrist_worker.start(index):

                self.log(
                    "Previous camera worker still running"
                )
                return

            self.log(
                f"Wrist camera {index} starting"
            )

        except Exception as e:

            self.log(str(e))

    def stop_camera(self):

        self.wrist_worker.stop()

        self.camera_label.config(
            image="",
            text="CAMERA STOPPED",
            width=40,
            height=15
        )

        self.camera_label.image = None

    def update_camera(self):

        rgb, stamp = self.wrist_worker.snapshot()

        if (
            rgb is not None
            and time.monotonic() - stamp < 1
            and not self.wrist_worker.stop_event.is_set()
        ):

            image = Image.fromarray(rgb)

            image.thumbnail((480, 360))

            photo = ImageTk.PhotoImage(image)

            self.camera_label.config(
                image=photo,
                text="",
                width=image.width,
                height=image.height
            )

            self.camera_label.image = photo

        else:

            self.camera_label.config(
                image="",
                text=self.wrist_worker.status,
                width=40,
                height=12
            )

            self.camera_label.image = None

        self.root.after(
            70, self.update_camera
        )

    def update_feedback(self):

        super().update_feedback()

        if self.connected and self.robot:

            try:

                msg = self.robot.GetArmGripperMsgs()

                if (
                    msg.time_stamp > 0
                    and msg.time_stamp != self.gripper_stamp
                ):

                    self.gripper_stamp = msg.time_stamp

                    self.gripper_update = (
                        time.monotonic()
                    )

                    self.gripper_m = (
                        msg.gripper_state.grippers_angle
                        / 1e6
                    )

            except Exception:

                self.gripper_m = None

        else:

            self.gripper_m = None
            self.gripper_stamp = 0
            self.gripper_update = 0

    def build_ai_window(self):

        self.ai_window = tk.Toplevel(self.root)

        self.ai_window.title(
            "Pi0.5 Inference Laboratory"
        )

        self.ai_window.geometry("960x760")

        self.ai_window.configure(bg=self.PANEL)

        self.ai_window.protocol(
            "WM_DELETE_WINDOW",
            self.hide_ai
        )

        self.label(
            self.ai_window,
            "Pi0.5 / REAL ROBOT INFERENCE",
            21
        ).pack(anchor="w", padx=20, pady=15)

        bar = tk.Frame(
            self.ai_window,
            bg=self.PANEL
        )

        bar.pack(fill="x", padx=20)

        self.task = tk.StringVar(value="red")

        self.camera_mode = tk.StringVar(
            value="wrist_only"
        )

        self.external_index = tk.StringVar(
            value=""
        )

        self.label(
            bar, "Task:"
        ).pack(side="left")

        ttk.Combobox(
            bar,
            textvariable=self.task,
            values=["red", "blue"],
            state="readonly",
            width=10
        ).pack(side="left", padx=8)

        self.label(
            bar, "Camera:"
        ).pack(side="left")

        ttk.Combobox(
            bar,
            textvariable=self.camera_mode,
            values=["wrist_only", "dual"],
            state="readonly",
            width=14
        ).pack(side="left", padx=8)

        self.label(
            bar, "External ID:"
        ).pack(side="left")

        ttk.Entry(
            bar,
            textvariable=self.external_index,
            width=5
        ).pack(side="left", padx=5)

        self.button(
            bar,
            "Start External",
            self.start_external
        ).pack(side="left", padx=4)

        self.button(
            bar,
            "Stop External",
            self.external_worker.stop
        ).pack(side="left", padx=4)

        controls = tk.Frame(
            self.ai_window,
            bg=self.PANEL
        )

        controls.pack(
            fill="x", padx=20, pady=15
        )

        self.button(
            controls,
            "INFER ONCE",
            self.infer_once,
            "#2563eb"
        ).pack(side="left", padx=4)

        self.button(
            controls,
            "CONTINUOUS",
            self.start_continuous
        ).pack(side="left", padx=4)

        self.button(
            controls,
            "STOP INFERENCE",
            self.stop_continuous,
            "#991b1b"
        ).pack(side="left", padx=4)

        self.ai_status = self.label(
            self.ai_window,
            "Model: NOT CONNECTED",
            12,
            self.GRAY
        )

        self.ai_status.pack(
            anchor="w", padx=20, pady=5
        )

        self.ai_summary = self.label(
            self.ai_window,
            "No prediction yet",
            12,
            self.ACCENT
        )

        self.ai_summary.pack(
            anchor="w", padx=20, pady=5
        )

        self.ai_text = tk.Text(
            self.ai_window,
            bg="#0f172a",
            fg=self.GREEN,
            font=("Monospace", 11),
            relief="flat"
        )

        self.ai_text.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        self.label(
            self.ai_window,
            "READ ONLY / NO MOTOR COMMANDS",
            12,
            self.RED
        ).pack(pady=10)

        self.ai_window.withdraw()

    def open_ai(self):

        self.ai_window.deiconify()
        self.ai_window.lift()

    def hide_ai(self):

        self.continuous = False
        self.ai_window.withdraw()

    def start_external(self):

        try:

            index = int(
                self.external_index.get()
            )

            if index < 0:
                raise ValueError(
                    "Invalid camera ID"
                )

            if index == int(
                self.camera_index.get()
            ):
                raise ValueError(
                    "External and wrist must differ"
                )

            if (
                self.wrist_worker.thread
                and self.wrist_worker.thread.is_alive()
                and self.wrist_worker.index == index
            ):
                raise ValueError(
                    "Camera used by wrist worker"
                )

            if not self.external_worker.start(index):

                raise RuntimeError(
                    "External worker still running"
                )

            self.ai_status.config(
                text=f"External camera {index} starting"
            )

        except Exception as e:

            self.ai_status.config(
                text=str(e),
                fg=self.RED
            )

    def start_continuous(self):

        self.continuous = True
        self.next_inference = 0

    def stop_continuous(self):

        self.continuous = False

        self.ai_status.config(
            text="Continuous inference stopped"
        )

    def infer_once(self):

        if self.busy:
            return

        try:

            now = time.monotonic()

            if (
                not self.connected
                or not self.feedback_valid
                or now - self.last_update > 0.6
            ):

                raise RuntimeError(
                    "Joint feedback missing or stale"
                )

            if (
                self.gripper_m is None
                or now - self.gripper_update > 0.6
            ):

                raise RuntimeError(
                    "Gripper feedback missing or stale"
                )

            wrist, wrist_stamp = (
                self.wrist_worker.snapshot()
            )

            if (
                wrist is None
                or now - wrist_stamp > 0.6
                or self.wrist_worker.stop_event.is_set()
            ):

                raise RuntimeError(
                    "Wrist image missing or stale"
                )

            if abs(
                wrist_stamp - self.last_update
            ) > 0.3:

                raise RuntimeError(
                    "Image/state receipt skew too large"
                )

            mode = self.camera_mode.get()
            prompt = self.task.get()

            top = None

            if mode == "dual":

                top, top_stamp = (
                    self.external_worker.snapshot()
                )

                if (
                    top is None
                    or now - top_stamp > 0.6
                    or self.external_worker.stop_event.is_set()
                ):

                    raise RuntimeError(
                        "Start external camera first"
                    )

                if abs(
                    top_stamp - wrist_stamp
                ) > 0.3:

                    raise RuntimeError(
                        "Camera receipt skew too large"
                    )

            q_deg = self.current.copy()
            raw_gripper_m = self.gripper_m

            state = make_state(
                np.radians(q_deg),
                raw_gripper_m
            )

            self.busy = True

            self.ai_status.config(
                text="Model: INFERENCING",
                fg=self.ACCENT
            )

            threading.Thread(
                target=self.inference_worker,
                args=(
                    wrist,
                    top,
                    state,
                    prompt,
                    mode,
                    q_deg,
                    raw_gripper_m
                ),
                daemon=True
            ).start()

        except Exception as e:

            self.continuous = False

            self.ai_status.config(
                text=str(e),
                fg=self.RED
            )

    def inference_worker(
        self,
        wrist,
        top,
        state,
        prompt,
        mode,
        q_deg,
        raw_gripper_m
    ):

        try:

            if self.client is None:

                self.client = connect(
                    host="127.0.0.1",
                    port=8000
                )

            observation = pack_observation(
                wrist_rgb=wrist,
                state=state,
                prompt=prompt,
                camera_mode=mode,
                top_rgb=top
            )

            actions, latency = predict(
                self.client,
                observation
            )

            actions = np.asarray(
                actions,
                dtype=np.float64
            )

            if (
                actions.shape != (20, 7)
                or not np.isfinite(actions).all()
            ):

                raise ValueError(
                    f"Invalid action shape/data: {actions.shape}"
                )

            joints_deg = np.degrees(
                actions[:, :6]
            )

            grip_mm = actions[:, 6] * 1000

            hardware_bad = (
                (
                    joints_deg
                    < self.hardware_limits[:, 0]
                )
                |
                (
                    joints_deg
                    > self.hardware_limits[:, 1]
                )
            )

            sdk_bad = (
                (
                    joints_deg
                    < self.sdk_limits[:, 0]
                )
                |
                (
                    joints_deg
                    > self.sdk_limits[:, 1]
                )
            )

            first_delta = float(
                np.max(
                    np.abs(
                        joints_deg[0] - q_deg
                    )
                )
            )

            report = {
                "task": prompt,
                "camera_mode": mode,
                "latency_ms": latency,
                "action_shape": [20, 7],
                "hardware_violations": int(
                    hardware_bad.sum()
                ),
                "sdk_violations": int(
                    sdk_bad.sum()
                ),
                "hardware_by_joint": (
                    hardware_bad.sum(axis=0).tolist()
                ),
                "sdk_by_joint": (
                    sdk_bad.sum(axis=0).tolist()
                ),
                "negative_gripper_count": int(
                    (grip_mm < 0).sum()
                ),
                "first_step_max_delta_deg": first_delta,
                "raw_gripper_feedback_m": raw_gripper_m,
                "motion_authorized": False
            }

            folder = self.result_dir / (
                datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )
            )

            folder.mkdir()

            Image.fromarray(wrist).save(
                folder / "wrist.png"
            )

            if top is not None:

                Image.fromarray(top).save(
                    folder / "external.png"
                )

            np.savez_compressed(
                folder / "prediction.npz",
                state=state,
                actions=actions
            )

            (folder / "report.json").write_text(
                json.dumps(
                    report,
                    indent=2
                )
            )

            self.results.put((
                "success",
                report,
                joints_deg,
                grip_mm,
                hardware_bad,
                sdk_bad,
                str(folder)
            ))

        except Exception as e:

            import traceback
            traceback.print_exc()

            self.client = None

            self.results.put(
                ("error", str(e))
            )

    def poll_results(self):

        try:

            while True:

                result = self.results.get_nowait()

                self.busy = False

                self.next_inference = (
                    time.monotonic() + 0.5
                )

                if result[0] == "error":

                    self.continuous = False

                    self.ai_status.config(
                        text=result[1],
                        fg=self.RED
                    )

                    continue

                (
                    _,
                    report,
                    joints,
                    grip,
                    hw_bad,
                    sdk_bad,
                    folder
                ) = result

                self.ai_status.config(
                    text="Model: ONLINE / Prediction complete",
                    fg=self.GREEN
                )

                self.ai_summary.config(
                    text=(
                        f"Latency: {report['latency_ms']:.1f} ms"
                        f"  |  Hardware: "
                        f"{report['hardware_violations']}/120"
                        f"  |  SDK: "
                        f"{report['sdk_violations']}/120"
                        f"  |  Gripper < 0: "
                        f"{report['negative_gripper_count']}/20"
                    )
                )

                self.ai_text.delete(
                    "1.0", "end"
                )

                self.ai_text.insert(
                    "end",
                    "STEP       J1      J2      J3"
                    "      J4      J5      J6"
                    "    GRIP(mm)    FLAG\n"
                )

                for i in range(20):

                    values = " ".join(
                        f"{x:7.2f}"
                        for x in joints[i]
                    )

                    flags = []

                    if hw_bad[i].any():
                        flags.append("HW")

                    if sdk_bad[i].any():
                        flags.append("SDK")

                    if grip[i] < 0:
                        flags.append("GRIP")

                    flag = (
                        ",".join(flags)
                        if flags else "--"
                    )

                    self.ai_text.insert(
                        "end",
                        f"{i+1:02d}    "
                        f"{values} "
                        f"{grip[i]:10.3f}    "
                        f"{flag}\n"
                    )

                self.ai_text.insert(
                    "end",
                    "\n" + json.dumps(
                        report, indent=2
                    )
                )

                self.ai_text.insert(
                    "end",
                    f"\n\nSaved: {folder}"
                    "\nNO MOTION COMMAND SENT\n"
                )

        except queue.Empty:

            pass

        if (
            self.continuous
            and not self.busy
            and time.monotonic() >= self.next_inference
        ):

            self.infer_once()

        self.root.after(
            100, self.poll_results
        )

    def close(self):

        self.continuous = False

        self.external_worker.stop()
        self.wrist_worker.stop()

        self.disconnect_robot()

        self.root.title(
            "PiPER H - Releasing resources..."
        )

        self.wait_for_shutdown()

    def wait_for_shutdown(self):

        workers = [
            self.external_worker,
            self.wrist_worker
        ]

        camera_busy = any(
            worker.thread is not None
            and worker.thread.is_alive()
            for worker in workers
        )

        if camera_busy or self.busy:

            self.root.after(
                100,
                self.wait_for_shutdown
            )
            return

        self.root.destroy()


if __name__ == "__main__":

    root = tk.Tk()

    app = ControlStudioV3(root)

    root.mainloop()
