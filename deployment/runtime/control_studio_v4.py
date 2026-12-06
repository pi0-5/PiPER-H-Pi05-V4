"""V4 read-only diagnostic GUI. V3 files and SDK protection unchanged."""
import tkinter as tk
import numpy as np
from control_studio_v3 import ControlStudioV3
from feedback_monitor_v4 import PassiveMonitor, diagnostic_gate

class ControlStudioV4(ControlStudioV3):
    def __init__(self, root):
        self.monitor = None
        self.raw_status = None
        super().__init__(root)
        self.result_dir = self.result_dir.parent / 'studio_v4'
        self.result_dir.mkdir(parents=True, exist_ok=True)
        root.title('PiPER H Control Studio V4 / READ ONLY')
        header = root.pack_slaves()[0]
        for widget in header.winfo_children():
            if isinstance(widget, tk.Label) and 'V3.0' in str(widget.cget('text')):
                widget.config(text='V4 / MOTION LOCKED')
        self.diag = tk.Toplevel(root)
        self.diag.title('V4 Raw CAN diagnostics')
        self.diag.geometry('780x420')
        self.diag.protocol('WM_DELETE_WINDOW', self.diag.withdraw)
        self.raw_status = tk.Label(self.diag, justify='left', anchor='nw', font=('monospace', 11), text='OFFLINE')
        self.raw_status.pack(fill='both', expand=True, padx=12, pady=12)
        self.button(header, 'V4 CAN', self.diag.deiconify, '#475569').pack(side='right', padx=5)
        self.diag.withdraw()
        self.log('V4 diagnostics ready. V2 endpoint only; V4 model unavailable.')

    def connect_robot(self):
        if self.connected:
            return
        super().connect_robot()
        if self.connected:
            try:
                self.monitor = PassiveMonitor('can0')
            except OSError as exc:
                self.log('Raw monitor unavailable: ' + str(exc))

    def disconnect_robot(self):
        if self.monitor is not None:
            self.monitor.close()
            self.monitor = None
        super().disconnect_robot()

    def raw_check(self):
        snap = self.monitor.snapshot() if self.monitor else {'valid': False, 'reason': 'Raw CAN offline'}
        limits = np.column_stack((np.maximum(self.hardware_limits[:,0], self.sdk_limits[:,0]),
                                  np.minimum(self.hardware_limits[:,1], self.sdk_limits[:,1])))
        ok, reason = diagnostic_gate(snap, self.current, limits)
        return snap, ok, reason

    def update_feedback(self):
        super().update_feedback()
        if self.raw_status is None:
            return
        snap, ok, reason = self.raw_check()
        if not ok:
            self.feedback_valid = False
        lines = ['READ ONLY / MOTION LOCKED', reason,
                 'Joint ages are userspace receipt times, not hardware timestamps.',
                 'Joint      raw (deg)       SDK (deg)       difference']
        if 'q_deg' in snap:
            for i, q in enumerate(snap['q_deg']):
                s = self.current[i]
                lines.append(f'J{i+1}         {q:9.3f}       {s:9.3f}       {q-s:9.3f}')
            lines.append('Group ages (ms): ' + ', '.join(f'{x:.1f}' for x in snap['ages_ms']))
            lines.append(f"Group skew (ms): {snap['skew_ms']:.1f}")
        lines.extend(['Gripper: SDK only; raw decoder not verified.',
                      'Model: existing V2 endpoint (identity not independently verified).',
                      'V4 inference gated until raw gripper and site validation.'])
        self.raw_status.config(text='\n'.join(lines))
        if self.connected and not ok:
            self.status.config(text='CAN: RAW CHECK FAILED', fg=self.RED)

    def infer_once(self):
        # Fail closed: raw gripper format and site coordinate consistency not verified.
        self.continuous = False
        self.ai_status.config(text='V4 inference locked: raw gripper / site validation pending', fg=self.RED)

if __name__ == '__main__':
    root = tk.Tk()
    app = ControlStudioV4(root)
    root.mainloop()
