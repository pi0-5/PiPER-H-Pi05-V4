import socket
import struct
import time
import json
import argparse

import numpy as np


class RawJointFeedback:

    GROUPS = {
        0x2A5: "joint_12",
        0x2A6: "joint_34",
        0x2A7: "joint_56"
    }

    def __init__(self, channel="can0"):

        self.sock = socket.socket(
            socket.PF_CAN,
            socket.SOCK_RAW,
            socket.CAN_RAW
        )

        filters = b"".join(
            struct.pack("=II", can_id, 0xE00007FF)
            for can_id in self.GROUPS
        )

        self.sock.setsockopt(
            socket.SOL_CAN_RAW,
            socket.CAN_RAW_FILTER,
            filters
        )

        self.sock.bind((channel,))
        self.sock.settimeout(0.1)

        self.values = {}
        self.stamps = {}
        self.counts = {}

    def receive(self):

        try:
            frame = self.sock.recv(16)

        except socket.timeout:
            return False

        stamp = time.monotonic()

        if len(frame) != 16:
            return False

        can_id, dlc, payload = struct.unpack(
            "=IB3x8s", frame
        )

        if can_id not in self.GROUPS:
            return False

        if dlc != 8:
            return False

        group = self.GROUPS[can_id]

        values = struct.unpack(">ii", payload)

        self.values[group] = values
        self.stamps[group] = stamp

        self.counts[group] = (
            self.counts.get(group, 0) + 1
        )

        return True

    def snapshot(self):

        required = list(self.GROUPS.values())

        if not all(g in self.values for g in required):

            return {
                "valid": False,
                "reason": "MISSING_JOINT_GROUP"
            }

        now = time.monotonic()

        ages = {
            g: now - self.stamps[g]
            for g in required
        }

        skew = (
            max(self.stamps.values())
            - min(self.stamps.values())
        )

        raw = []

        for g in required:
            raw.extend(self.values[g])

        angles = np.asarray(raw) / 1000.0

        valid = (
            max(ages.values()) <= 0.1
            and skew <= 0.05
        )

        return {
            "valid": valid,
            "raw_joint_values": raw,
            "joint_angles_deg": angles.tolist(),
            "joint_angles_rad":
                np.radians(angles).tolist(),
            "group_age_ms": {
                k: v * 1000
                for k, v in ages.items()
            },
            "group_skew_ms": skew * 1000,
            "group_counts": self.counts.copy(),
            "timestamp_source": "userspace_receive",
            "real_motion_authorized": False
        }

    def close(self):

        self.sock.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channel",
        default="can0"
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=3
    )

    args = parser.parse_args()

    if not 0 < args.seconds <= 60:
        raise ValueError("Invalid duration")

    reader = RawJointFeedback(args.channel)

    start = time.monotonic()
    last_print = start

    try:

        while time.monotonic() - start < args.seconds:

            reader.receive()

            now = time.monotonic()

            if now - last_print >= 0.5:

                print(json.dumps(
                    reader.snapshot(),
                    indent=2
                ))

                last_print = now

    finally:

        elapsed = time.monotonic() - start

        print("\n========== CAN GROUP RATES ==========")

        for name in reader.GROUPS.values():

            count = reader.counts.get(name, 0)

            print(
                name,
                round(count / elapsed, 2),
                "Hz"
            )

        reader.close()

    print("PASSIVE RECEIVE ONLY")
    print("NO CAN COMMAND SENT")
    print("REAL MOTION DISABLED")


if __name__ == "__main__":
    main()
