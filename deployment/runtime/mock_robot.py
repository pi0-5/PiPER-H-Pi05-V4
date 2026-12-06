import time
import numpy as np


class MockRobot:

    def __init__(self, initial_state=None):

        if initial_state is None:
            initial_state = np.zeros(7)

        self.state = np.asarray(
            initial_state,
            dtype=float
        ).copy()

        if self.state.shape != (7,):
            raise ValueError("Invalid initial state")

        if not np.isfinite(self.state).all():
            raise ValueError("Invalid state values")

        self.connected = True
        self.stopped = False
        self.execution_count = 0
        self.feedback_fault = False

    def read_state(self):

        if not self.connected:
            raise ConnectionError("Robot disconnected")

        if self.feedback_fault:
            raise TimeoutError("Mock feedback timeout")

        return self.state.copy(), time.monotonic()

    def execute(self, action, duration):

        if not self.connected:
            raise ConnectionError("Robot disconnected")

        if self.stopped:
            raise RuntimeError("Robot stopped")

        action = np.asarray(action, dtype=float)

        if action.shape != (7,):
            raise ValueError("Invalid action shape")

        if not np.isfinite(action).all():
            raise ValueError("Invalid action values")

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid duration")

        time.sleep(duration)

        self.state = action.copy()
        self.execution_count += 1

        return self.state.copy()

    def stop(self):

        self.stopped = True

    def disconnect(self):

        self.connected = False
        self.stopped = True
