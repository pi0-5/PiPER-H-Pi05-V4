"""Linux PiPER-H Control Studio V5 continuous teaching GUI."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from camera_worker import CameraWorker
from studio_v5_recording import (
    CAN_IDS, MAX_AGE, VIEWS, audit, discard, metadata, new_episode, record, set_status,
)
from studio_v5_robot import HOME_HOLD_S, Robot, home_motion, limits_deg, motion_plan, verify_zero
from moveit_auto_home import MoveItAutoHome

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
STATUSES = {"recording": "录制中断或进行中", "pending": "待审查", "passed": "有效",
            "review": "问题数据 / 人工保留", "discarded": "已舍弃"}


class DemoRobot:
    """In-process teaching source for exercising the UI without CAN."""
    def __init__(self):
        self.demo_started = None

    def read(self):
        now = time.monotonic()
        t = 0 if self.demo_started is None else now - self.demo_started
        amount = math.sin(math.pi * t / 3) ** 2 if 0 < t < 3 else 0
        q = [10 * amount, 15 * amount, -20 * amount, 0., 0., 0.]
        return dict(q_deg=q, sdk_q_deg=q, width_m=.03 * amount, joint_ok=True, sdk_joint_ok=True,
                    status_ok=True, fault=None, speed_rad_s=[0.] * 6,
                    stamps=dict.fromkeys(CAN_IDS, now), issues=[])

    def close(self):
        pass


class DemoCamera:
    def __init__(self, view):
        self.view = view
        self.status = "OFFLINE"
        self.index = 0
        self.image = None

    def start(self, index):
        self.index = index
        color = "#24435d" if self.view == "wrist" else "#385941"
        image = Image.new("RGB", (640, 480), color)
        ImageDraw.Draw(image).text((25, 25), f"DEMO / {self.view.upper()} CAMERA {index}", fill="white")
        self.image = np.asarray(image)
        self.status = "LIVE"
        return True

    def snapshot(self):
        return self.image, time.monotonic() if self.image is not None else 0

    def stop(self):
        self.status = "OFFLINE"
        self.image = None


class ControlStudioV5:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.hardware = json.loads(args.hardware.read_text(encoding="utf-8"))
        self.config = json.loads(args.config.read_text(encoding="utf-8"))
        self.bounds = limits_deg(self.hardware)
        self.output = args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.robot = None
        self.cameras = [DemoCamera(view) if args.demo else CameraWorker() for view in VIEWS]
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.operation = None
        self.closing = False
        self.verifying = False
        self.zero_since = None
        self.zero_stamp = None
        self.verified = False
        self.fault_latched = False
        self.episode = None
        # When enabled in the field configuration, return to the validated home
        # path immediately after the operator ends a recording.  The motion
        # safety checks remain in studio_v5_robot.motion_plan/home_motion.
        self.review_after_home = False
        self.reading = None
        self.photos = [None, None]
        self.last_preview_stamps = [0, 0]
        self.build()
        self.refresh_table()
        self.refresh()

    def build(self):
        root = self.root
        root.title("PiPER-H Control Studio V5" + (" / 离线演示" if self.args.demo else ""))
        root.minsize(950, 720)
        root.protocol("WM_DELETE_WINDOW", self.close)

        connection = ttk.Frame(root, padding=8)
        connection.pack(fill="x")
        self.connect_button = ttk.Button(connection, text="连接 CAN", command=self.connect)
        self.connect_button.pack(side="left", padx=4)
        self.disconnect_button = ttk.Button(connection, text="断开 CAN", command=self.disconnect)
        self.disconnect_button.pack(side="left", padx=4)
        self.robot_label = ttk.Label(connection, text="机械臂未连接")
        self.robot_label.pack(side="left", padx=10)

        views = ttk.Frame(root, padding=(8, 0))
        views.pack(fill="x")
        self.camera_indices = []
        self.previews = []
        self.camera_statuses = []
        for i, (view, name) in enumerate(zip(VIEWS, ("腕部相机", "外部相机"))):
            group = ttk.LabelFrame(views, text=name, padding=6)
            group.grid(row=0, column=i, sticky="nsew", padx=4)
            views.columnconfigure(i, weight=1, uniform="camera")
            toolbar = ttk.Frame(group)
            toolbar.pack(fill="x")
            index = tk.StringVar(value=str(self.config[f"{view}_camera"]))
            self.camera_indices.append(index)
            ttk.Entry(toolbar, textvariable=index, width=5).pack(side="left")
            ttk.Button(toolbar, text="打开", command=lambda i=i: self.open_camera(i)).pack(side="left", padx=4)
            ttk.Button(toolbar, text="关闭", command=lambda i=i: self.stop_camera(i)).pack(side="left")
            status = ttk.Label(toolbar, text="OFFLINE")
            status.pack(side="left", padx=8)
            self.camera_statuses.append(status)
            preview = tk.Label(group, text="待连接", background="#18242d", foreground="white")
            preview.pack(fill="both", expand=True, pady=(4, 0))
            self.previews.append(preview)

        panel = ttk.LabelFrame(root, text="连续示教采集", padding=8)
        panel.pack(fill="both", expand=True, padx=12, pady=8)
        toolbar = ttk.Frame(panel)
        toolbar.pack(fill="x")
        self.home_button = ttk.Button(toolbar, text="回零 / 校验零位", command=self.home)
        self.home_button.pack(side="left")
        self.cancel_home_button = ttk.Button(toolbar, text="取消回零", command=self.cancel_home)
        self.cancel_home_button.pack(side="left", padx=4)
        self.task = tk.StringVar(value="red")
        ttk.Combobox(toolbar, values=["red", "blue"], textvariable=self.task, state="readonly",
                     width=6).pack(side="left", padx=8)
        self.start_button = ttk.Button(toolbar, text="开始采集", command=self.start_recording)
        self.start_button.pack(side="left")
        self.end_button = ttk.Button(toolbar, text="结束采集", command=self.cancel.set)
        self.end_button.pack(side="left", padx=4)
        if self.args.demo:
            ttk.Button(toolbar, text="模拟示教动作", command=self.demo_action).pack(side="left", padx=4)
        self.count = ttk.Label(toolbar)
        self.count.pack(side="right")
        self.status = ttk.Label(panel, text="连接 CAN 和两个相机，然后点回零 / 校验零位。")
        self.status.pack(anchor="w", pady=6)
        ttk.Label(panel, text=f"数据目录  {self.output}").pack(anchor="w")

        columns = ("episode", "task", "status", "frames", "issues")
        self.table = ttk.Treeview(panel, columns=columns, show="headings", height=7)
        for name, text, width in zip(columns, ("示教", "任务", "状态", "有效窗口帧数", "问题"),
                                     (235, 88, 160, 100, 330)):
            self.table.heading(name, text=text)
            self.table.column(name, width=width, stretch=name in ("episode", "issues"))
        self.table.tag_configure("problem", foreground="#a52717")
        scroll = ttk.Scrollbar(panel, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Double-1>", self.inspect)
        ttk.Button(panel, text="查看 / 继续审查所选记录", command=self.inspect).pack(anchor="w", pady=4)

    def set_status(self, text):
        self.status.configure(text=text)
        print(f"[V5] {text}", flush=True)

    def refresh_table(self):
        chosen = self.table.selection()
        self.table.delete(*self.table.get_children())
        valid = 0
        for folder in sorted(self.output.glob("episode_*"), reverse=True):
            try:
                meta = metadata(folder)
                result = json.loads((folder / "audit.json").read_text(encoding="utf-8")) if (
                    folder / "audit.json").is_file() else {}
                state = meta["status"]
                issues = result.get("issues", [])
                codes = ", ".join(dict.fromkeys(item["code"] for item in issues))
                task = meta["task"] + (" / 演示" if meta.get("simulation") else "")
                window_frames = result.get("window_frames", "") if result.get("window_ticks") else "—"
                valid += state == "passed" and bool(meta.get("simulation")) == self.args.demo
                self.table.insert("", "end", iid=str(folder), values=(folder.name, task,
                    STATUSES.get(state, state), window_frames, codes),
                    tags=("problem",) if issues else ())
            except (OSError, KeyError, ValueError) as exc:
                self.table.insert("", "end", iid=str(folder), values=(folder.name, "", "索引损坏", "", str(exc)),
                                  tags=("problem",))
        self.count.configure(text=f"有效数据  {valid}")
        if chosen and self.table.exists(chosen[0]):
            self.table.selection_set(chosen[0])

    def start_job(self, name, function):
        self.operation = name
        self.cancel.clear()

        def worker():
            try:
                self.events.put(("done", (name, function(), None)))
            except Exception as exc:
                self.events.put(("done", (name, None, str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def connect(self):
        if self.operation or self.robot:
            return
        self.start_job("connect", DemoRobot if self.args.demo else lambda: Robot(self.hardware["can_name"]))

    def disconnect(self):
        if self.operation:
            return
        robot, self.robot = self.robot, None
        self.verified = self.verifying = False
        self.reading = None
        if robot:
            robot.close()

    def open_camera(self, index):
        if self.operation == "record":
            return
        try:
            n = int(self.camera_indices[index].get())
            other = self.cameras[1-index]
            if n < 0 or (other.status != "OFFLINE" and other.index == n):
                raise ValueError("请为两个窗口选择不同的非负相机号")
            if not self.cameras[index].start(n):
                raise ValueError("相机线程仍在运行，请关闭后再打开")
        except ValueError as exc:
            self.set_status(str(exc))

    def stop_camera(self, index):
        if self.operation != "record":
            self.cameras[index].stop()

    def start_zero_verification(self):
        self.verifying = True
        self.verified = False
        self.zero_since = None
        self.zero_stamp = None
        self.set_status("等待六轴零位稳定 0.5 秒")

    def home(self):
        if not self.robot or self.operation or self.fault_latched:
            return
        self.verifying = self.verified = False
        try:
            reading = self.robot.read()
        except Exception as exc:
            self.set_status(f"读取回零反馈失败：{exc}")
            return
        if verify_zero(reading) or self.args.demo:
            self.start_zero_verification()
            return
        try:
            motion_plan(self.hardware, self.config["home"])
        except (KeyError, TypeError, ValueError) as exc:
            self.start_zero_verification()
            self.set_status(f"{exc}。按现场流程人工到零位后等待校验")
            return
        if messagebox.askyesno("回零", "确认人员和障碍物已离开经验证的回零路径，然后开始回零？"):
            self.set_status("正在回零")
            self.start_job("home", lambda: home_motion(self.robot, self.hardware, self.config["home"],
                          self.cancel, lambda text: self.events.put(("log", text))))

    def start_auto_home(self):
        """Start the validated return path without the manual confirmation dialog."""
        if not self.robot or self.operation or self.fault_latched:
            return False
        if self.config.get("home_planner", "manual") == "moveit":
            moveit_settings = self.config.get("moveit", {})
            try:
                planner = MoveItAutoHome(
                    moveit_settings,
                    lambda text: self.events.put(("log", text)),
                )
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self.set_status(f"MoveIt 自动回零未启动：{exc}")
                return False
            self.verifying = False
            self.verified = False
            self.review_after_home = True
            self.set_status("采集结束，正在请求 MoveIt 自动回零")
            self.start_job(
                "moveit_home",
                lambda: planner.plan_and_execute(
                    current_deg=self.robot.read()["q_deg"],
                    cancel=self.cancel,
                ),
            )
            return True
        try:
            # Validate configuration before starting a motion thread.  The
            # worker performs the live feedback, path, current, and fault
            # checks again while moving.
            motion_plan(self.hardware, self.config["home"])
        except (KeyError, TypeError, ValueError) as exc:
            self.set_status(f"自动回零未启动：{exc}")
            return False

        self.verifying = False
        self.verified = False
        self.review_after_home = True
        self.set_status("采集结束，正在自动回零")
        self.start_job(
            "home",
            lambda: home_motion(
                self.robot,
                self.hardware,
                self.config["home"],
                self.cancel,
                lambda text: self.events.put(("log", text)),
            ),
        )
        return True

    def cancel_home(self):
        if self.operation in ("home", "moveit_home"):
            self.cancel.set()
        else:
            self.verifying = self.verified = False
            self.set_status("零位校验已取消")

    def camera_snapshots(self):
        return [camera.snapshot() for camera in self.cameras]

    def cameras_ready(self):
        frames = self.camera_snapshots()
        now = time.monotonic()
        return all(frame is not None and 0 <= now - stamp <= MAX_AGE for frame, stamp in frames)

    def start_recording(self):
        if self.operation or not self.robot or not self.verified or self.fault_latched:
            return
        try:
            reading = self.robot.read()
            if not verify_zero(reading) or not self.cameras_ready():
                raise ValueError("零位校验已失效，或双相机画面尚未就绪")
            if reading["width_m"] is None or reading["issues"]:
                raise ValueError("关节或宽度反馈尚未就绪：" + ", ".join(reading["issues"]))
            self.episode = new_episode(self.output, self.task.get(), self.args.demo, reading,
                                       {view: cam.index for view, cam in zip(VIEWS, self.cameras)})
        except Exception as exc:
            self.verified = False
            self.set_status(str(exc))
            return
        self.verified = self.verifying = False
        self.set_status("持续录制中。完成整段抓放动作后点击结束采集")
        self.start_job("record", lambda: record(self.episode, self.robot.read, self.camera_snapshots, self.cancel))

    def demo_action(self):
        if self.args.demo and self.operation == "record":
            self.robot.demo_started = time.monotonic()

    def review(self, folder):
        if messagebox.askyesno("保留本次数据", f"{folder.name}\n保留并开始裁剪和审查？"):
            self.episode = folder
            self.set_status("正在裁剪和审查")
            self.start_job("audit", lambda: audit(folder, self.bounds))
        else:
            discard(folder)
            self.set_status("已舍弃本次数据")
        self.refresh_table()

    def inspect(self, event=None):
        chosen = self.table.selection()
        if not chosen or self.operation:
            return
        folder = Path(chosen[0])
        try:
            if metadata(folder)["status"] in ("pending", "recording"):
                self.review(folder)
            elif (folder / "audit.json").is_file():
                report = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
                lines = [f"{r['code']} 帧 {r['tick']} {r['detail'] or ''}" for r in report["issues"][:12]]
                messagebox.showinfo("审查结果", "\n".join([str(folder), *lines, "完整结果见 audit.json"]))
        except Exception as exc:
            self.set_status(f"读取记录失败：{exc}")

    def complete_job(self, name, result, error):
        self.operation = None
        if error:
            self.set_status(f"{name}：{error}")
        if name == "connect" and result:
            self.robot = result
            self.set_status("已启动机械臂反馈读取")
        elif name == "home":
            if error:
                self.review_after_home = False
                # Distinguish configuration/start failures from a hardware stop by conservatively blocking retries.
                self.fault_latched = True
                self.set_status(f"回零中止：{error}。检查故障并按现场流程确认后重启 V5")
            elif not self.closing:
                if self.review_after_home:
                    self.review_after_home = False
                    self.refresh_table()
                    self.review(self.episode)
                else:
                    self.start_zero_verification()
        elif name == "moveit_home":
            if error:
                self.review_after_home = False
                self.fault_latched = True
                self.set_status(f"MoveIt 回零中止：{error}。检查 ROS、控制器和现场急停")
            elif not self.closing:
                self.review_after_home = False
                self.refresh_table()
                self.review(self.episode)
        if self.closing:
            return
        if name == "record":
            self.refresh_table()
            if self.config.get("auto_home_after_recording", False) and not self.args.demo:
                if not self.start_auto_home():
                    # Keep the existing review flow available when the field
                    # configuration is incomplete or fails validation.
                    self.review(self.episode)
            else:
                self.review(self.episode)
        elif name == "audit" and result:
            if result["passed"]:
                set_status(self.episode, "passed")
                self.set_status(f"审查通过，保留 {result['window_frames']} 帧有效窗口")
            else:
                self.refresh_table()
                codes = ", ".join(dict.fromkeys(r["code"] for r in result["issues"]))
                if messagebox.askyesno("发现问题", f"{codes}\n详情已写入终端和 audit.json。\n保留供人工审查？"):
                    set_status(self.episode, "review")
                    self.set_status("已保留问题数据供人工审查")
                else:
                    discard(self.episode)
                    self.set_status("已舍弃问题数据")
            self.refresh_table()

    def update_zero(self, reading):
        if self.operation or not (self.verifying or self.verified):
            return
        if not verify_zero(reading):
            self.zero_since = self.zero_stamp = None
            if self.verified:
                self.verified = False
                self.set_status("零位校验失效，请重新校验")
            return
        stamp = min(reading["stamps"].get(cid, 0) for cid in CAN_IDS[:3])
        if self.verifying and stamp > 0 and (self.zero_stamp is None or stamp > self.zero_stamp):
            if self.zero_stamp is None or stamp - self.zero_stamp > MAX_AGE:
                self.zero_since = stamp
            self.zero_stamp = stamp
            if stamp - self.zero_since >= HOME_HOLD_S:
                self.verified = True
                self.verifying = False
                self.set_status("零位已校验，可以开始采集")

    def refresh(self):
        try:
            while True:
                try:
                    event, payload = self.events.get_nowait()
                except queue.Empty:
                    break
                if event == "done":
                    self.complete_job(*payload)
                else:
                    self.set_status(payload)
            if self.closing:
                if not self.operation:
                    self.disconnect()
                    for camera in self.cameras:
                        camera.stop()
                    self.root.destroy()
                    return
            else:
                self.refresh_live()
        except Exception as exc:
            self.set_status(f"界面操作失败：{exc}")
        self.root.after(60, self.refresh)

    def refresh_live(self):
        if self.robot is not None and self.operation != "home":
            try:
                self.reading = self.robot.read()
                self.update_zero(self.reading)
                q = self.reading["q_deg"]
                current = self.reading.get("j2_current_a")
                label = " / ".join(f"J{i} {x:.2f}°" for i, x in enumerate(q, 1)) if q else "反馈缺失"
                if not self.reading["joint_ok"]:
                    label += " / 反馈过期"
                if self.reading["fault"]:
                    label += " / " + self.reading["fault"]
                if current is not None:
                    label += f" / J2 {current:.3f} A"
                self.robot_label.configure(text=label)
            except Exception as exc:
                self.robot_label.configure(text=f"读取反馈失败：{exc}")
                self.verified = False
                self.zero_since = self.zero_stamp = None
        elif not self.robot:
            self.robot_label.configure(text="机械臂未连接")
        frames = self.camera_snapshots()
        for i, (frame, stamp) in enumerate(frames):
            self.camera_statuses[i].configure(text=self.cameras[i].status)
            if frame is not None and stamp != self.last_preview_stamps[i]:
                image = Image.fromarray(frame)
                image.thumbnail((400, 300))
                self.photos[i] = ImageTk.PhotoImage(image)
                self.previews[i].configure(image=self.photos[i], text="")
                self.last_preview_stamps[i] = stamp
            elif frame is None:
                self.previews[i].configure(image="", text="待连接")
        idle = self.operation is None
        enabled = (
            (self.connect_button, idle and self.robot is None),
            (self.disconnect_button, idle and self.robot is not None),
            (self.home_button, idle and self.robot is not None and not self.fault_latched),
            (self.cancel_home_button, self.operation in ("home", "moveit_home") or self.verifying),
            (self.start_button, idle and self.verified and not self.fault_latched
             and all(frame is not None and 0 <= time.monotonic()-stamp <= MAX_AGE for frame, stamp in frames)),
            (self.end_button, self.operation == "record" and not self.cancel.is_set()),
        )
        for button, active in enabled:
            button.state(["!disabled" if active else "disabled"])

    def close(self):
        if self.operation == "record" and not messagebox.askyesno("退出", "停止录制并将本次数据留为待审查？"):
            return
        self.closing = True
        self.cancel.set()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hardware", type=Path, default=CONFIG_DIR / "piper_h_hardware.json")
    cli.add_argument("--config", type=Path, default=CONFIG_DIR / "studio_v5.json")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--demo", action="store_true", help="Use two mock cameras and simulated feedback")
    args = cli.parse_args()
    session = Path.home() / "PiPER_H_field_release"
    args.output = (args.output or session / ("pi05_demos_v5_demo" if args.demo else "pi05_demos_v5")).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".studio_v5.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.exit(1, f"该数据目录已有 V5 实例：{args.output}\n")
        root = tk.Tk()
        ControlStudioV5(root, args)
        root.mainloop()


if __name__ == "__main__":
    main()
