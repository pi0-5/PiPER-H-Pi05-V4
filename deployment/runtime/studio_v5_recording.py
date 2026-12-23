"""Continuous two-view recording, derived activity window and episode review."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
from PIL import Image

FPS = 20
PERIOD = 1 / FPS
MAX_AGE = .10
MAX_SKEW = .05
VIEWS = ("wrist", "external")
CAN_IDS = ("2A5", "2A6", "2A7", "2A8")
IMAGE_SIZE = (640, 480)
WINDOW_RULE = dict(version=1, lag_samples=3, joint_threshold_deg=.45, gripper_threshold_m=.0015,
                   context_s=.30, min_frames=21)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def metadata(folder):
    return json.loads((folder / "episode.json").read_text(encoding="utf-8"))


def set_status(folder, status):
    meta = metadata(folder)
    meta["status"] = status
    write_json(folder / "episode.json", meta)


def discard(folder):
    set_status(folder, "discarded")
    shutil.rmtree(folder)


def new_episode(output, task, simulation, zero_reading, camera_indices):
    name = datetime.now().strftime("episode_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    folder = output / name
    folder.mkdir()
    for key in VIEWS:
        (folder / key).mkdir()
    write_json(folder / "episode.json", dict(format="piper_h_continuous_v5", task=task,
               simulation=simulation, status="recording", fps=FPS, zero_deg=zero_reading["q_deg"],
               camera_indices=camera_indices, recorded_at=datetime.now().astimezone().isoformat()))
    return folder


def record(folder, read_robot, read_images, stop):
    started = time.monotonic()
    previous_cameras = {}
    tick = 0
    try:
        with (folder / "frames.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            while not stop.is_set():
                if stop.wait(max(0, started + tick * PERIOD - time.monotonic())):
                    break
                now = time.monotonic()
                tick = max(tick, int((now - started) / PERIOD))
                state = read_robot()
                images = read_images()
                now = time.monotonic()
                cameras, issues = {}, list(state["issues"])
                for view, (rgb, stamp) in zip(VIEWS, images):
                    if rgb is None or not 0 <= now - stamp <= MAX_AGE:
                        issues.append(f"CAMERA_LOST_OR_STALE {view}")
                        continue
                    if stamp <= previous_cameras.get(view, 0):
                        issues.append(f"CAMERA_FRAME_REUSED {view}")
                        continue
                    previous_cameras[view] = stamp
                    filename = f"{view}/{tick:06d}.jpg"
                    path = folder / filename
                    temp = path.with_suffix(".tmp")
                    Image.fromarray(rgb).save(temp, format="JPEG", quality=90)
                    temp.replace(path)
                    cameras[view] = dict(path=filename, stamp=stamp)
                row = dict(tick=tick, stamp=now, cameras=cameras, q_deg=state["q_deg"],
                           width_m=state["width_m"], can_stamps=state["stamps"], issues=issues)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                tick += 1
    except Exception as exc:
        (folder / "recording_error.txt").write_text(str(exc), encoding="utf-8")
        raise
    finally:
        set_status(folder, "pending")


def read_rows(folder):
    path = folder / "frames.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def activity_window(rows, vectors):
    rule = WINDOW_RULE
    lag = rule["lag_samples"]
    active = []
    for i in range(lag, len(rows)):
        a, b = vectors[i - lag], vectors[i]
        if a is None or b is None or rows[i]["tick"] - rows[i-lag]["tick"] != lag:
            continue
        if len({rows[j]["tick"] for j in range(i-lag, i+1)}) != lag + 1:
            continue
        delta = np.abs(b - a)
        if np.max(delta[:6]) >= rule["joint_threshold_deg"] or delta[6] >= rule["gripper_threshold_m"]:
            active.append(i)
    # Require adjacent activity detections to keep isolated noise from defining a boundary.
    supported = [i for i, j in zip(active, active[1:]) if j == i + 1]
    if not supported:
        return None
    start = rows[supported[0] - lag]["stamp"] - rule["context_s"]
    end = rows[supported[-1] + 1]["stamp"] + rule["context_s"]
    indices = [i for i, r in enumerate(rows) if start <= r["stamp"] <= end]
    return indices[0], indices[-1] + 1


def audit(folder, bounds):
    issues = []

    def issue(code, tick=None, detail=None):
        issues.append(dict(code=code, tick=tick, detail=detail))

    try:
        rows = read_rows(folder)
        if any(type(r["tick"]) is not int or r["tick"] < 0 or not math.isfinite(r["stamp"]) for r in rows):
            raise ValueError("采样编号或时间戳无效")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        issue("RAW_FORMAT", detail=str(exc))
        rows = []
    if (folder / "recording_error.txt").is_file():
        issue("RECORDING_ERROR", detail=(folder / "recording_error.txt").read_text(encoding="utf-8"))
    vectors = []
    for row in rows:
        try:
            values = np.r_[np.asarray(row["q_deg"], dtype=float), float(row["width_m"])]
            if values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError("Invalid state")
        except (ValueError, TypeError, KeyError):
            values = None
        vectors.append(values)
    window = activity_window(rows, vectors)
    if window is None:
        issue("NO_ACTIVITY_WINDOW")
    first, last = window or (0, len(rows))
    selected = rows[first:last]
    if len(selected) < WINDOW_RULE["min_frames"]:
        issue("WINDOW_TOO_SHORT", detail=str(len(selected)))
    if any(a["tick"] >= b["tick"] or a["stamp"] >= b["stamp"] for a, b in zip(rows, rows[1:])):
        issue("TIME_ORDER")

    previous = None
    for row, values in zip(selected, vectors[first:last]):
        tick, stamp = row["tick"], row["stamp"]
        for reason in row.get("issues", []):
            issue("CAPTURE", tick, reason)
        if values is None:
            issue("STATE_FORMAT", tick)
        else:
            for i in np.flatnonzero((values[:6] < bounds[:, 0]) | (values[:6] > bounds[:, 1])):
                issue("JOINT_LIMIT", tick, f"J{i+1}={values[i]:.3f}°")
            if not 0 <= values[6] <= .07:
                issue("GRIPPER_RANGE", tick, f"{values[6]*1000:.3f} mm")
        cam_stamps = []
        can_stamps = []
        for view in VIEWS:
            try:
                image = row["cameras"][view]
                expected = f"{view}/{tick:06d}.jpg"
                path = folder / expected
                if image["path"] != expected or not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Unexpected image path")
                with Image.open(path) as img:
                    if img.size != IMAGE_SIZE or img.mode != "RGB" or img.format != "JPEG":
                        raise ValueError(f"Expected RGB JPEG {IMAGE_SIZE}, got {img.mode} {img.size} {img.format}")
                    img.load()
                ts = image["stamp"]
                if not 0 <= stamp - ts <= MAX_AGE:
                    raise ValueError("Stale camera timestamp")
                if previous and ts <= previous.get("cameras", {}).get(view, {}).get("stamp", 0):
                    raise ValueError("Camera timestamp did not advance")
                cam_stamps.append(ts)
            except (KeyError, OSError, ValueError, TypeError) as exc:
                issue("IMAGE_FORMAT_OR_LOSS", tick, f"{view}: {exc}")
        for cid in CAN_IDS:
            try:
                ts = row["can_stamps"][cid]
                if not 0 <= stamp - ts <= MAX_AGE:
                    raise ValueError("Stale CAN timestamp")
                if previous and ts <= previous.get("can_stamps", {}).get(cid, 0):
                    raise ValueError("CAN group did not advance")
                can_stamps.append(ts)
            except (KeyError, ValueError, TypeError) as exc:
                issue("CAN_GAP", tick, f"{cid}: {exc}")
        stamps = cam_stamps + can_stamps
        if stamps and max(stamps) - min(stamps) > MAX_SKEW:
            issue("IMAGE_STATE_SKEW", tick, f"{(max(stamps)-min(stamps))*1000:.1f} ms")
        if previous and (tick != previous["tick"] + 1 or stamp - previous["stamp"] > .10):
            issue("SAMPLE_GAP", tick, f"Previous tick {previous['tick']}")
        previous = row

    result = dict(passed=not issues, rule=WINDOW_RULE, raw_frames=len(rows),
                  window_frames=len(selected) if window else 0,
                  window_ticks=[selected[0]["tick"], selected[-1]["tick"]] if window else None,
                  issues=issues)
    if window:
        with (folder / "window.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
            out = csv.writer(stream)
            out.writerow(["tick", "monotonic_s", "wrist_jpeg", "external_jpeg",
                          *[f"j{i}_rad" for i in range(1, 7)], "gripper_width_m"])
            for row, values in zip(selected, vectors[first:last]):
                state = [*np.radians(values[:6]), values[6]] if values is not None else [""] * 7
                out.writerow([row["tick"], row["stamp"], *[row.get("cameras", {}).get(v, {}).get("path", "")
                              for v in VIEWS], *state])
        (folder / "window.csv.tmp").replace(folder / "window.csv")
    else:
        (folder / "window.csv").unlink(missing_ok=True)
    write_json(folder / "audit.json", result)
    for entry in issues:
        print(f"[V5审查] {folder.name} {json.dumps(entry, ensure_ascii=False)}", flush=True)
    return result
