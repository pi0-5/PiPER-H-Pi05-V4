"""Capture passive PiPER-H feedback and compare the same frames across SDKs."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import statistics
import struct
import time
import uuid

from feedback_monitor_v4 import FeedbackCache, GROUPS

GRIPPER = 0x2A8
JOINT_IDS = tuple(GROUPS)
FEEDBACK_IDS = JOINT_IDS + (GRIPPER,)
KIND = "piper_feedback_capture_v1"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "piper_h_hardware.json"


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def package_version(*names):
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return "unknown"


def raw_sample(frames, stamp):
    """Apply the same joint freshness and decoding as the V4 monitor."""
    cache = FeedbackCache()
    for cid in JOINT_IDS:
        received, payload = frames[cid]
        cache.accept(struct.pack("=IB3x8s", cid, 8, payload), received)
    snapshot = cache.snapshot(stamp)
    if not snapshot["valid"]:
        return None
    received, payload = frames.get(GRIPPER, (float("-inf"), b""))
    joint_stamps = [frames[cid][0] for cid in JOINT_IDS]
    if 0 <= stamp - received <= 0.1 and all(abs(received - t) <= 0.05 for t in joint_stamps):
        grip_int, effort, status, mode = struct.unpack(">ihBB", payload)
        grip = dict(raw_i32=grip_int, effort_i16=effort, status_byte=status, mode_byte=mode,
                    width_mm=grip_int / 1000 if mode == 0 else None,
                    angle_deg=grip_int / 1000 if mode == 1 else None,
                    age_ms=(stamp - received) * 1000)
        ids = FEEDBACK_IDS
    else:
        grip = None
        ids = JOINT_IDS
    return dict(frames={hex(cid): frames[cid][1].hex() for cid in ids},
                joints_deg=snapshot["q_deg"].tolist(), joint_ages_ms=snapshot["ages_ms"],
                joint_skew_ms=snapshot["skew_ms"], gripper=grip)


def capture(args):
    import can

    interface = args.interface
    channel = args.channel or ("0" if interface == "agx_cando" else "can0")
    filters = [dict(can_id=cid, can_mask=0x7FF, extended=False) for cid in FEEDBACK_IDS]
    frames, counts, samples = {}, dict.fromkeys(FEEDBACK_IDS, 0), []
    previous_joint_stamps = None
    with can.Bus(interface=interface, channel=channel, bitrate=1_000_000,
                 can_filters=filters, ignore_config=True) as physical_bus:
        start = time.monotonic()
        next_sample = start + 0.2
        while (now := time.monotonic()) < start + args.seconds:
            msg = physical_bus.recv(timeout=min(0.05, start + args.seconds - now))
            now = time.monotonic()
            if (msg is not None and msg.arbitration_id in FEEDBACK_IDS and len(msg.data) == 8
                    and not (msg.is_extended_id or msg.is_remote_frame or msg.is_error_frame or msg.is_fd)):
                cid = msg.arbitration_id
                counts[cid] += 1
                frames[cid] = now, bytes(msg.data)
            if now < next_sample or any(cid not in frames for cid in JOINT_IDS):
                continue
            stamps = tuple(frames[cid][0] for cid in JOINT_IDS)
            if previous_joint_stamps is not None and not all(
                new > old for new, old in zip(stamps, previous_joint_stamps)
            ):
                continue
            sample = raw_sample(frames, now)
            if sample is not None:
                samples.append(dict(elapsed_s=now - start, **sample))
                previous_joint_stamps = stamps
                next_sample = now + 0.2

    save(args.output, dict(kind=KIND, pose=args.pose, interface=interface, channel=channel,
                           receive_counts={hex(cid): count for cid, count in counts.items()},
                           samples=samples))
    print(f"{len(samples)} fresh joint samples, {sum(s['gripper'] is not None for s in samples)} "
          f"with fresh gripper frames. Saved {args.output}")
    if not samples:
        raise ValueError(f"No fresh joint samples. Frame counts: {counts}")


def load_capture(path):
    contents = path.read_bytes()
    capture_data = json.loads(contents)
    if capture_data.get("kind") != KIND or not capture_data.get("samples"):
        raise ValueError(f"Invalid or empty feedback capture: {path}")
    return capture_data, hashlib.sha256(contents).hexdigest()


def replay_frames(can, sample):
    for cid, payload in sample["frames"].items():
        yield can.Message(arbitration_id=int(cid, 16), data=bytes.fromhex(payload),
                          is_extended_id=False, timestamp=time.time(), check=True)


def decode_windows(args, data):
    import can
    from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config

    channel = "piper-diagnostic-" + uuid.uuid4().hex
    firmware = getattr(PiperFW, args.firmware.upper())
    config = create_agx_arm_config(robot=ArmModel.PIPER_H, firmeware_version=firmware,
                                   interface="virtual", channel=channel)
    robot = AgxArmFactory.create_arm(config)
    parser = robot._parser  # The same per-group timestamps checked by record_v4.py.
    rows = []
    with can.Bus(interface="virtual", channel=channel, ignore_config=True) as replay_bus:
        try:
            robot.connect()
            effector = robot.init_effector("agx_gripper")

            def joint_stamps():
                return tuple(getattr(getattr(parser, group, None), "timestamp", 0) or 0
                             for group in GROUPS.values())

            def gripper_stamp():
                return getattr(effector.get_gripper_status(), "timestamp", 0) or 0

            for sample in data["samples"]:
                before = joint_stamps()
                grip_before = gripper_stamp()
                for message in replay_frames(can, sample):
                    replay_bus.send(message, timeout=0.1)
                deadline = time.monotonic() + 0.5
                expect_grip = sample["gripper"] is not None
                while time.monotonic() < deadline:
                    if all(a > b for a, b in zip(joint_stamps(), before)) and (
                        not expect_grip or gripper_stamp() > grip_before
                    ):
                        break
                    time.sleep(0.002)
                row = dict(joints_deg=None, gripper=None)
                after = joint_stamps()
                if all(a > b for a, b in zip(after, before)):
                    feedback = robot.get_joint_angles()
                    if feedback is not None and len(feedback.msg) == 6:
                        row["joints_deg"] = [math.degrees(q) for q in feedback.msg]
                if expect_grip and gripper_stamp() > grip_before:
                    msg = effector.get_gripper_status().msg
                    row["gripper"] = dict(mode=msg.mode, value=msg.value,
                                          width_mm=msg.value * 1000 if msg.mode == "width" else None,
                                          status_code=getattr(msg, "status_code", None))
                rows.append(row)
        finally:
            robot.disconnect()
    return dict(version=package_version("pyAgxArm"), firmware_driver=args.firmware.upper(), samples=rows)


def decode_ubuntu(data):
    import can
    from piper_sdk import C_PiperInterface_V2

    decoders = [
        C_PiperInterface_V2(can_name=f"feedback-replay-{i}", can_auto_init=False,
                            start_sdk_joint_limit=limited, start_sdk_gripper_limit=limited)
        for i, limited in enumerate((False, True))
    ]
    rows = []
    for sample in data["samples"]:
        result = {}
        for label, sdk in zip(("unclipped", "studio"), decoders):
            joints, grip = {}, None
            for message in replay_frames(can, sample):
                is_grip = message.arbitration_id == GRIPPER
                get_feedback = sdk.GetArmGripperMsgs if is_grip else sdk.GetArmJointMsgs
                before = get_feedback().time_stamp
                sdk.ParseCANFrame(message)
                feedback = get_feedback()
                if feedback.time_stamp <= before:
                    continue
                if is_grip:
                    grip = feedback.gripper_state.grippers_angle
                else:
                    start = 2 * JOINT_IDS.index(message.arbitration_id) + 1
                    for axis in range(start, start + 2):
                        joints[axis] = getattr(feedback.joint_state, f"joint_{axis}") / 1000
            result[label] = dict(joints_deg=[joints[i] for i in range(1, 7)] if len(joints) == 6 else None,
                                 gripper_i32=grip)
        rows.append(result)
    studio = decoders[1]
    return dict(version=package_version("piper_sdk"), samples=rows,
                sdk_joint_limits_deg=[
                    [round(math.degrees(x), 3) for x in studio.GetSDKJointLimitParam(f"j{i}")]
                    for i in range(1, 7)
                ],
                sdk_gripper_limits_mm=[x * 1000 for x in studio.GetSDKGripperRangeParam()])


def limits():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    hardware = config["hardware_joint_limits_deg"]
    studio = [[math.degrees(x) for x in pair] for pair in config["sdk_joint_limits_rad"]]
    return hardware, studio


def spread(values):
    if not values:
        return "missing"
    return f"{statistics.median(values):+.3f} [{min(values):+.3f}, {max(values):+.3f}] (n={len(values)})"


def report(data, windows, ubuntu):
    hardware, studio = limits()
    print(f"Pose {data['pose']} | pyAgxArm {windows['version']} ({windows['firmware_driver']})"
          f" | piper_sdk {ubuntu['version']} | {len(data['samples'])} raw samples")
    print("All summaries: median [min, max] (n=valid samples). Differences are paired by capture row.")
    print("SDK 'studio': both SDK limit flags enabled, as in Control Studio."
          f" SDK gripper limits (mm): {ubuntu['sdk_gripper_limits_mm']}")
    paired = list(zip(data["samples"], windows["samples"], ubuntu["samples"]))
    for axis in range(6):
        print(f"J{axis + 1} deg | hardware config {hardware[axis]} | SDK config "
              f"{[round(x, 3) for x in studio[axis]]} | replay SDK "
              f"{ubuntu['sdk_joint_limits_deg'][axis]}")
        raw_values = [r["joints_deg"][axis] for r, _, _ in paired]
        lo, hi = hardware[axis]
        print(f"  raw CAN       {spread(raw_values)}; outside hardware config: "
              f"{sum(not lo <= x <= hi for x in raw_values)}")
        for name, values in (
            ("pyAgxArm", [w["joints_deg"] for _, w, _ in paired]),
            ("SDK unclipped", [u["unclipped"]["joints_deg"] for _, _, u in paired]),
            ("SDK studio", [u["studio"]["joints_deg"] for _, _, u in paired]),
        ):
            valid_pairs = [(v[axis], r) for v, r in zip(values, raw_values) if v is not None]
            print(f"  {name:13} {spread([v for v, _ in valid_pairs])}; "
                  f"delta to raw {spread([v - r for v, r in valid_pairs])}")

    raw_grips = [r["gripper"] for r, _, _ in paired if r["gripper"] is not None]
    print("Gripper | raw mode bytes:", sorted({g["mode_byte"] for g in raw_grips}),
          "| status bytes:", sorted({g["status_byte"] for g in raw_grips}))
    print("  raw signed field:", spread([g["raw_i32"] for g in raw_grips]))
    print("  raw angle deg (mode=1):", spread([g["angle_deg"] for g in raw_grips if g["angle_deg"] is not None]))
    print("  Width-mode rows only (raw mode=0; mm):")
    widths = [(r["gripper"]["width_mm"], w["gripper"], u) for r, w, u in paired
              if r["gripper"] is not None and r["gripper"]["width_mm"] is not None]
    print("  raw CAN:", spread([r for r, _, _ in widths]),
          "| negative rows:", sum(r < 0 for r, _, _ in widths))
    for name, values in (
        ("pyAgxArm", [(w["width_mm"], r) for r, w, _ in widths if w is not None]),
        ("SDK unclipped", [(u["unclipped"]["gripper_i32"], r) for r, _, u in widths]),
        ("SDK studio", [(u["studio"]["gripper_i32"], r) for r, _, u in widths]),
    ):
        scale = 1 if name == "pyAgxArm" else 1000
        valid_pairs = [(v / scale, r) for v, r in values if v is not None]
        print(f"  {name:13} {spread([v for v, _ in valid_pairs])}; "
              f"delta to raw {spread([v - r for v, r in valid_pairs])}")
    print("  pyAgxArm modes:", sorted({w["gripper"]["mode"] for _, w, _ in paired
                                      if w["gripper"] is not None}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture", help="Receive feedback from a physical CAN adapter")
    record.add_argument("--interface", choices=("socketcan", "agx_cando"), default="socketcan")
    record.add_argument("--channel", help="Default: can0 for SocketCAN, 0 for agx_cando")
    record.add_argument("--pose", required=True)
    record.add_argument("--seconds", type=float, default=3)
    record.add_argument("--output", type=Path, required=True)
    for command in ("windows", "ubuntu"):
        decoder = commands.add_parser(command, help=f"Decode a capture using the {command} SDK")
        decoder.add_argument("capture", type=Path)
        decoder.add_argument("--output", type=Path, required=True)
        if command == "windows":
            decoder.add_argument("--firmware", default="DEFAULT", help="Match recorder config; e.g. DEFAULT or V189")
    compare = commands.add_parser("compare", help="Compare the two SDK results and raw frames")
    compare.add_argument("capture", type=Path)
    compare.add_argument("windows", type=Path)
    compare.add_argument("ubuntu", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "capture":
            if not 0.5 <= args.seconds <= 60:
                raise ValueError("--seconds must be between 0.5 and 60")
            capture(args)
            return
        data, digest = load_capture(args.capture)
        if args.command == "compare":
            results = []
            for source in ("windows", "ubuntu"):
                decoded = json.loads(getattr(args, source).read_text(encoding="utf-8"))
                if (decoded.get("source") != source or decoded.get("capture_sha256") != digest
                        or len(decoded["samples"]) != len(data["samples"])):
                    raise ValueError(f"{source} results do not match this capture")
                results.append(decoded)
            report(data, *results)
        else:
            decoded = decode_windows(args, data) if args.command == "windows" else decode_ubuntu(data)
            save(args.output, dict(source=args.command, capture_sha256=digest, **decoded))
            print(f"Saved {len(decoded['samples'])} replay rows to {args.output}")
    except (OSError, ModuleNotFoundError, AttributeError, KeyError, RuntimeError, ValueError) as exc:
        cli.exit(1, f"Feedback diagnostic: {exc}\n")


if __name__ == "__main__":
    main()
