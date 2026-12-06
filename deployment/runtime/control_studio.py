import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk
from piper_sdk import C_PiperInterface_V2


class ControlStudio:

    BG = "#10151e"
    PANEL = "#1b2330"
    FG = "#e5eaf2"
    ACCENT = "#60a5fa"
    GREEN = "#34d399"
    RED = "#fb7185"
    GRAY = "#94a3b8"

    LIMITS = [
        (-149.99, 149.99),
        (0, 179.9),
        (-169.99, 0),
        (-99.98, 99.98),
        (-69.9, 69.9),
        (-119.99, 119.99),
    ]

    def __init__(self, root):

        self.root = root
        self.root.title("PiPER H Control Studio V2.0")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 750)
        self.root.configure(bg=self.BG)

        self.robot = None
        self.camera = None
        self.connected = False
        self.current = np.zeros(6)
        self.feedback_valid = False
        self.last_stamp = 0
        self.last_update = 0

        self.targets = [
            tk.DoubleVar(value=0)
            for _ in range(6)
        ]

        self.actual_labels = []
        self.target_labels = []

        self.build_ui()

        self.build_v2_panel()
        self.update_safety_status()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.update_feedback()
        self.update_camera()

    def button(self, parent, text, command,
               color=None):

        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color or "#334155",
            fg=self.FG,
            activebackground="#475569",
            activeforeground="white",
            relief="flat",
            padx=14,
            pady=8,
            font=("Arial", 10)
        )

    def label(self, parent, text, size=11,
              color=None):

        return tk.Label(
            parent,
            text=text,
            bg=self.PANEL,
            fg=color or self.FG,
            font=("Arial", size)
        )

    def build_ui(self):

        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=24, pady=18)

        tk.Label(
            header,
            text="PiPER H / Control Studio",
            bg=self.BG,
            fg=self.FG,
            font=("Arial", 25, "bold")
        ).pack(side="left")

        tk.Label(
            header,
            text="V2.0  ·  MOTION LOCKED",
            bg=self.BG,
            fg=self.GREEN,
            font=("Arial", 13, "bold")
        ).pack(side="right")

        main = tk.Frame(self.root, bg=self.BG)
        main.pack(fill="both", expand=True, padx=24)

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left = tk.Frame(
            main, bg=self.PANEL, padx=18, pady=18
        )

        left.grid(
            row=0, column=0,
            sticky="nsew", padx=(0, 8)
        )

        right = tk.Frame(
            main, bg=self.PANEL, padx=18, pady=18
        )

        right.grid(
            row=0, column=1,
            sticky="nsew", padx=(8, 0)
        )

        self.label(
            left, "JOINT CONTROL", 18
        ).pack(anchor="w")

        toolbar = tk.Frame(left, bg=self.PANEL)
        toolbar.pack(fill="x", pady=15)

        self.button(
            toolbar, "Connect CAN",
            self.connect_robot
        ).pack(side="left", padx=3)

        self.button(
            toolbar, "Disconnect",
            self.disconnect_robot
        ).pack(side="left", padx=3)

        self.button(
            toolbar, "Sync Target",
            self.sync_target
        ).pack(side="left", padx=3)

        self.status = self.label(
            left, "CAN: DISCONNECTED",
            color=self.RED
        )
        self.status.pack(anchor="w", pady=5)

        for i in range(6):

            row = tk.Frame(left, bg=self.PANEL)
            row.pack(fill="x", pady=5)

            self.label(
                row, f"J{i+1}", 14
            ).pack(side="left", padx=5)

            actual = self.label(
                row, " --.--°", 11,
                self.GREEN
            )

            actual.pack(side="left", padx=8)
            self.actual_labels.append(actual)

            self.button(
                row, "-",
                lambda j=i: self.adjust(j, -1)
            ).pack(side="left")

            scale = tk.Scale(
                row,
                from_=self.LIMITS[i][0],
                to=self.LIMITS[i][1],
                resolution=0.1,
                variable=self.targets[i],
                orient="horizontal",
                showvalue=False,
                bg=self.PANEL,
                fg=self.FG,
                troughcolor="#0f172a",
                highlightthickness=0,
                length=170
            )

            scale.pack(
                side="left",
                fill="x",
                expand=True
            )

            self.button(
                row, "+",
                lambda j=i: self.adjust(j, 1)
            ).pack(side="left")

            target = self.label(
                row, "0.0°", 11,
                self.ACCENT
            )

            target.pack(side="right", padx=5)
            self.target_labels.append(target)

        self.gripper_label = self.label(
            left, "Gripper: -- mm",
            13, self.GREEN
        )
        self.gripper_label.pack(
            anchor="w", pady=15
        )

        posebar = tk.Frame(left, bg=self.PANEL)
        posebar.pack(fill="x", pady=6)

        self.button(
            posebar, "Zero Preview",
            self.zero_preview
        ).pack(side="left", padx=3)

        self.button(
            posebar, "Save Pose",
            self.save_pose
        ).pack(side="left", padx=3)

        self.button(
            posebar, "Load Pose",
            self.load_pose
        ).pack(side="left", padx=3)

        self.button(
            left, "CHECK TARGET / DRY RUN",
            self.preview,
            "#2563eb"
        ).pack(fill="x", pady=15)

        self.label(
            right, "WRIST CAMERA", 18
        ).pack(anchor="w")

        cam_bar = tk.Frame(right, bg=self.PANEL)
        cam_bar.pack(fill="x", pady=12)

        self.label(
            cam_bar, "Device:"
        ).pack(side="left")

        self.camera_index = tk.StringVar(value="4")

        ttk.Entry(
            cam_bar,
            textvariable=self.camera_index,
            width=5
        ).pack(side="left", padx=8)

        self.button(
            cam_bar, "Start Camera",
            self.start_camera
        ).pack(side="left", padx=3)

        self.button(
            cam_bar, "Stop Camera",
            self.stop_camera
        ).pack(side="left", padx=3)

        self.camera_label = tk.Label(
            right,
            text="CAMERA OFFLINE",
            bg="#0a0f17",
            fg=self.GRAY,
            font=("Arial", 16),
            width=40,
            height=15
        )

        self.camera_label.pack(fill="x", pady=8)

        self.label(
            right, "SYSTEM LOG", 14
        ).pack(anchor="w", pady=(15, 5))

        self.logbox = tk.Text(
            right,
            height=10,
            bg="#0f172a",
            fg=self.GREEN,
            insertbackground="white",
            relief="flat",
            font=("Monospace", 10)
        )

        self.logbox.pack(fill="both", expand=True)

        tk.Label(
            self.root,
            text=(
                "READ-ONLY HARDWARE MODE  |  "
                "Motor commands disabled  |  "
                "PiPER H / Pi0.5"
            ),
            bg=self.BG,
            fg=self.GRAY,
            font=("Arial", 10)
        ).pack(pady=12)

        self.log("Control Studio initialized.")

    def log(self, text):

        timestamp = time.strftime("%H:%M:%S")

        self.logbox.insert(
            "end", f"[{timestamp}] {text}\n"
        )

        self.logbox.see("end")

    def connect_robot(self):

        if self.connected:
            return

        robot = None

        try:

            robot = C_PiperInterface_V2(
                can_name="can0",
                start_sdk_joint_limit=True,
                start_sdk_gripper_limit=True
            )

            robot.ConnectPort(piper_init=False)

            self.robot = robot
            self.connected = True
            self.feedback_valid = False
            self.last_stamp = 0
            self.last_update = time.monotonic()

            self.log("CAN connected. Read-only mode.")

        except Exception as e:

            if robot is not None:
                try:
                    robot.DisconnectPort()
                except Exception:
                    pass

            self.robot = None
            self.connected = False
            self.log(str(e))

    def disconnect_robot(self):

        self.connected = False
        self.feedback_valid = False

        if self.robot is not None:
            try:
                self.robot.DisconnectPort()
            except Exception as e:
                self.log(str(e))

        self.robot = None

        self.status.config(
            text="CAN: DISCONNECTED",
            fg=self.RED
        )

        for label in self.actual_labels:
            label.config(text="--.--°")

        self.gripper_label.config(
            text="Gripper: -- mm"
        )

        self.log("CAN disconnected.")

    def update_feedback(self):

        if self.connected and self.robot is not None:

            try:

                msg = self.robot.GetArmJointMsgs()

                if (
                    msg.Hz > 0
                    and msg.time_stamp > self.last_stamp
                ):

                    q = np.array([
                        getattr(
                            msg.joint_state,
                            f"joint_{i}"
                        ) / 1000
                        for i in range(1, 7)
                    ])

                    if np.isfinite(q).all():

                        self.current = q
                        self.last_stamp = msg.time_stamp
                        self.last_update = time.monotonic()
                        self.feedback_valid = True

                        for i in range(6):

                            self.actual_labels[i].config(
                                text=f"{q[i]:.2f}°"
                            )

                if (
                    time.monotonic()
                    - self.last_update > 1
                ):
                    self.feedback_valid = False

                grip = self.robot.GetArmGripperMsgs()

                width = (
                    grip.gripper_state.grippers_angle
                    / 1000
                )

                self.gripper_label.config(
                    text=f"Gripper: {width:.2f} mm"
                )

                self.status.config(
                    text=(
                        f"CAN: LIVE  |  {msg.Hz:.0f} Hz"
                        if self.feedback_valid
                        else "CAN: WAITING / STALE"
                    ),
                    fg=(
                        self.GREEN
                        if self.feedback_valid
                        else self.RED
                    )
                )

            except Exception as e:

                self.feedback_valid = False
                self.status.config(
                    text="CAN: ERROR",
                    fg=self.RED
                )

        for i in range(6):
            self.target_labels[i].config(
                text=f"{self.targets[i].get():.1f}°"
            )

        self.root.after(
            100, self.update_feedback
        )

    def adjust(self, idx, delta):

        value = self.targets[idx].get() + delta

        lo, hi = self.LIMITS[idx]

        if lo <= value <= hi:
            self.targets[idx].set(value)
        else:
            self.log(f"J{idx+1}: limit reached.")

    def sync_target(self):

        if not self.feedback_valid:
            self.log("No valid joint feedback.")
            return

        for i in range(6):
            self.targets[i].set(
                float(self.current[i])
            )

        self.log("Targets synchronized.")

    def zero_preview(self):

        for variable in self.targets:
            variable.set(0)

        self.log("Zero target prepared. No motion.")

    def get_target(self):

        return np.array([
            var.get() for var in self.targets
        ])

    def valid_target(self, q):

        if q.shape != (6,):
            return False

        if not np.isfinite(q).all():
            return False

        return all(
            lo <= angle <= hi
            for angle, (lo, hi)
            in zip(q, self.LIMITS)
        )

    def preview(self):

        target = self.get_target()

        if not self.valid_target(target):
            self.log("Rejected: joint limits.")
            return

        sdk_target = np.rint(
            target * 1000
        ).astype(int)

        self.log(f"Target: {target.tolist()}")
        self.log(f"SDK: {sdk_target.tolist()}")

        if self.feedback_valid:

            delta = target - self.current

            self.log(
                f"Delta: {delta.round(3).tolist()}"
            )

        self.log("DRY RUN: no motion command sent.")

    def save_pose(self):

        if not self.feedback_valid:

            messagebox.showwarning(
                "Warning",
                "No valid actual joint feedback."
            )

            return

        filename = filedialog.asksaveasfilename(
            initialdir=str(
                Path.home() /
                "PiPER_H_field_release/configs"
            ),
            defaultextension=".json",
            initialfile="observation_pose.json",
            filetypes=[("JSON", "*.json")]
        )

        if not filename:
            return

        data = {
            "joint_angles_deg": self.current.tolist(),
            "source": "actual_joint_feedback",
            "motion_verified": False,
            "saved_at": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        Path(filename).write_text(
            json.dumps(data, indent=4)
        )

        self.log(f"Pose saved: {filename}")

    def load_pose(self):

        filename = filedialog.askopenfilename(
            filetypes=[("JSON", "*.json")]
        )

        if not filename:
            return

        try:

            data = json.loads(
                Path(filename).read_text()
            )

            q = np.array(
                data["joint_angles_deg"],
                dtype=float
            )

            if not self.valid_target(q):
                raise ValueError("Invalid pose")

            for i in range(6):
                self.targets[i].set(float(q[i]))

            self.log("Pose loaded as preview only.")

        except Exception as e:
            self.log(f"Load failed: {e}")

    def start_camera(self):

        self.stop_camera()

        try:

            index = int(self.camera_index.get())

            self.camera = cv2.VideoCapture(
                index, cv2.CAP_V4L2
            )

            self.camera.set(
                cv2.CAP_PROP_FRAME_WIDTH, 640
            )

            self.camera.set(
                cv2.CAP_PROP_FRAME_HEIGHT, 480
            )

            self.camera.set(
                cv2.CAP_PROP_FPS, 30
            )

            if not self.camera.isOpened():

                self.stop_camera()
                self.log("Camera open failed.")
                return

            self.log(f"Camera {index} started.")

        except Exception as e:
            self.log(str(e))

    def update_camera(self):

        if self.camera is not None:

            ok, frame = self.camera.read()

            if ok:

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(rgb)
                image.thumbnail((540, 405))

                photo = ImageTk.PhotoImage(image)

                self.camera_label.config(
                    image=photo,
                    text="",
                    width=image.width,
                    height=image.height
                )

                self.camera_label.image = photo

        self.root.after(
            50, self.update_camera
        )

    def stop_camera(self):

        if self.camera is not None:
            self.camera.release()

        self.camera = None

        self.camera_label.config(
            image="",
            text="CAMERA OFFLINE",
            width=40,
            height=15
        )

        self.camera_label.image = None

    def close(self):

        self.stop_camera()
        self.disconnect_robot()
        self.root.destroy()



    def build_v2_panel(self):

        panel = tk.Frame(
            self.root,
            bg=self.PANEL,
            padx=16,
            pady=10
        )

        panel.pack(
            fill="x",
            padx=24,
            pady=8,
            before=self.root.pack_slaves()[1]
        )

        self.label(
            panel,
            "MOTION CONTROL / SAFETY",
            14
        ).pack(anchor="w")

        status_row = tk.Frame(panel, bg=self.PANEL)
        status_row.pack(fill="x", pady=5)

        self.motor_status = self.label(
            status_row,
            "Motors: UNKNOWN",
            11,
            self.GRAY
        )

        self.motor_status.pack(side="left", padx=8)

        self.arm_status = self.label(
            status_row,
            "Arm: UNKNOWN",
            11,
            self.GRAY
        )

        self.arm_status.pack(side="left", padx=8)

        self.safety_status = self.label(
            status_row,
            "Safety: LOCKED",
            11,
            self.RED
        )

        self.safety_status.pack(side="right", padx=8)

        control_row = tk.Frame(panel, bg=self.PANEL)
        control_row.pack(fill="x")

        self.speed = tk.IntVar(value=5)

        self.label(
            control_row,
            "Speed preview (%):"
        ).pack(side="left")

        tk.Scale(
            control_row,
            from_=1,
            to=20,
            variable=self.speed,
            orient="horizontal",
            bg=self.PANEL,
            fg=self.FG,
            highlightthickness=0,
            length=120
        ).pack(side="left", padx=5)

        self.button(
            control_row,
            "PREPARE COMMAND",
            self.prepare_motion,
            "#2563eb"
        ).pack(side="left", padx=5)

        self.button(
            control_row,
            "HOME PREVIEW",
            self.prepare_home
        ).pack(side="left", padx=5)

        execute_btn = self.button(
            control_row,
            "EXECUTE / LOCKED",
            self.motion_locked
        )

        execute_btn.config(state="disabled")
        execute_btn.pack(side="left", padx=5)

        stop_btn = self.button(
            control_row,
            "STOP / UNAVAILABLE",
            self.motion_locked,
            "#991b1b"
        )

        stop_btn.config(state="disabled")
        stop_btn.pack(side="left", padx=5)

        self.log("V2.0 safety monitor initialized.")
        self.log("Actual motion remains disabled.")

    def motion_locked(self):

        self.log("Motion is locked.")

    def update_safety_status(self):

        if not self.connected or self.robot is None:

            self.motor_status.config(
                text="Motors: UNKNOWN",
                fg=self.GRAY
            )

            self.arm_status.config(
                text="Arm: OFFLINE",
                fg=self.GRAY
            )

        else:

            try:

                enabled = list(
                    self.robot.GetArmEnableStatus()
                )

                count = sum(bool(x) for x in enabled)

                if len(enabled) != 6:
                    raise ValueError("Invalid motor status")

                self.motor_status.config(
                    text=f"Motors: {count}/6 reported enabled",
                    fg=self.GREEN if count == 6 else self.GRAY
                )

                msg = self.robot.GetArmStatus()
                status = msg.arm_status

                error = getattr(
                    status,
                    "err_code",
                    None
                )

                if not self.feedback_valid:

                    text = "Arm: FEEDBACK STALE"
                    color = self.RED

                elif error != 0:

                    text = f"Arm: ERROR/UNKNOWN {error}"
                    color = self.RED

                else:

                    text = "Arm: ERROR CODE 0"
                    color = self.GREEN

                self.arm_status.config(
                    text=text,
                    fg=color
                )

            except Exception:

                self.motor_status.config(
                    text="Motors: UNKNOWN",
                    fg=self.GRAY
                )

                self.arm_status.config(
                    text="Arm: STATUS ERROR",
                    fg=self.RED
                )

        self.safety_status.config(
            text="Safety: MOTION LOCKED",
            fg=self.RED
        )

        self.root.after(
            300,
            self.update_safety_status
        )

    def prepare_motion(self):

        if not self.connected or not self.feedback_valid:

            self.log("Rejected: no valid joint feedback.")
            return

        if time.monotonic() - self.last_update > 1:

            self.log("Rejected: stale joint feedback.")
            return

        target = self.get_target()

        if not self.valid_target(target):

            self.log("Rejected: target exceeds joint limits.")
            return

        if not self.valid_target(self.current):

            self.log("Rejected: current state outside limits.")
            return

        delta = target - self.current

        max_delta = float(np.max(np.abs(delta)))

        if max_delta > 1.000001:

            self.log(
                f"Rejected: max delta {max_delta:.3f} deg > 1 deg."
            )

            return

        sdk_target = np.rint(
            target * 1000
        ).astype(int)

        command = {
            "mode": "MOVE_J",
            "speed_percent_preview": self.speed.get(),
            "current_deg": self.current.tolist(),
            "target_deg": target.tolist(),
            "delta_deg": delta.tolist(),
            "sdk_target": sdk_target.tolist(),
            "motion_authorized": False
        }

        self.log("===== MOTION COMMAND PREVIEW =====")

        for key, value in command.items():

            self.log(f"{key}: {value}")

        self.log("No motor command sent.")

    def prepare_home(self):

        self.zero_preview()

        self.log("Home target prepared.")
        self.log("Return path has not been validated.")
        self.log("Actual motion remains locked.")


if __name__ == "__main__":
    root = tk.Tk()
    app = ControlStudio(root)
    root.mainloop()
