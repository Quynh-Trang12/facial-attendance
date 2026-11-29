"""Camera selection independent of the capture worker and Tk widgets."""

import platform
from pathlib import Path


class CameraSource:
    """Open exactly the selected device; never fall back to another camera."""

    def __init__(self, index=0):
        self.index = index

    def choices(self):
        """Read Linux device names without opening cameras or interrupting capture.

        Other platforms expose index choices, not a claim of detected hardware.
        The editable selector also accepts indices outside the suggested range.
        """
        devices = {self.index: f"Camera {self.index}"}
        if platform.system() == "Linux":
            for node in Path("/sys/class/video4linux").glob("video*"):
                suffix = node.name.removeprefix("video")
                if not suffix.isdecimal():
                    continue
                index = int(suffix)
                try:
                    name = (node / "name").read_text().strip()
                except OSError:
                    name = "Camera"
                devices[index] = f"{index}: {name} (/dev/video{index})"
        else:
            devices.update({i: f"Camera {i}" for i in range(10)})
        return dict(sorted(devices.items()))

    def __call__(self):
        # OpenCV is optional for lightweight contract tests and CLI help.
        import cv2

        camera = cv2.VideoCapture(self.index)
        try:
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except (OSError, cv2.error):
            pass  # Some capture backends do not support this latency hint.
        return camera
