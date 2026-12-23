import threading
import time

import cv2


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
