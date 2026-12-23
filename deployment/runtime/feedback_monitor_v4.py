"""Passive diagnostic only; timestamps are userspace receipt times."""
import socket
import struct
import threading
import time
import numpy as np

GROUPS = {0x2A5: 'joint_12', 0x2A6: 'joint_34', 0x2A7: 'joint_56'}

class FeedbackCache:
    def __init__(self, extra_ids=()):
        self.lock = threading.Lock()
        self.frames = {}
        self.extra_ids = tuple(extra_ids)
        self.payloads = {}

    def accept(self, frame, stamp):
        if len(frame) != 16:
            return False
        cid, dlc, payload = struct.unpack('=IB3x8s', frame)
        if (cid not in GROUPS and cid not in self.extra_ids) or dlc != 8:
            return False
        with self.lock:
            if cid in GROUPS:
                self.frames[cid] = (stamp, struct.unpack('>ii', payload))
            if self.extra_ids:
                self.payloads[cid] = (stamp, payload)
        return True

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            frames = self.frames.copy()
            payloads = self.payloads.copy()
        extra = {'payloads': payloads} if self.extra_ids else {}
        if any(k not in frames for k in GROUPS):
            return {'valid': False, 'reason': 'Missing CAN group', **extra}
        stamps = [frames[k][0] for k in GROUPS]
        ages = [(now-t)*1000 for t in stamps]
        skew = (max(stamps)-min(stamps))*1000
        q = np.array([x for k in GROUPS for x in frames[k][1]]) / 1000.0
        valid = min(ages) >= 0 and max(ages) <= 100 and skew <= 50
        return {'valid': valid, 'reason': 'OK' if valid else 'Stale / skewed CAN groups',
                'q_deg': q, 'ages_ms': ages, 'skew_ms': skew, 'stamp': max(stamps),
                **extra}

class PassiveMonitor:
    def __init__(self, channel='can0', extra_ids=()):
        self.cache = FeedbackCache(extra_ids)
        self.stop_event = threading.Event()
        self.error = None
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            self.sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                b''.join(struct.pack('=II', k, 0xE00007FF) for k in (*GROUPS, *extra_ids)))
            self.sock.bind((channel,))
            self.sock.settimeout(.05)
        except Exception:
            self.sock.close()
            raise
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    frame = self.sock.recv(16)
                except socket.timeout:
                    continue
                self.cache.accept(frame, time.monotonic())
        except OSError as exc:
            if not self.stop_event.is_set():
                self.error = str(exc)
        finally:
            self.sock.close()

    def snapshot(self):
        if self.error or not self.thread.is_alive():
            return {'valid': False, 'reason': self.error or 'Monitor stopped'}
        return self.cache.snapshot()

    def close(self):
        self.stop_event.set()
        self.thread.join(.3)


def diagnostic_gate(snapshot, sdk_deg, limits, tolerance_deg=.1):
    if not snapshot.get('valid'):
        return False, snapshot.get('reason', 'No raw feedback')
    q = np.asarray(snapshot['q_deg'])
    sdk = np.asarray(sdk_deg)
    if q.shape != (6,) or sdk.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(sdk).all():
        return False, 'Invalid joint feedback'
    if np.any(q < limits[:,0]) or np.any(q > limits[:,1]):
        return False, 'Raw joints outside deployment limits'
    if np.max(np.abs(q-sdk)) > tolerance_deg:
        return False, 'Raw / SDK mismatch'
    return True, 'Joint diagnostic passed; not safety certified'
