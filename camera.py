"""Camera access for the health check (Alt 2). Returns grayscale frames as 2-D uint8 arrays.
 
Real camera: Raspberry Pi camera module through picamera2, or a USB camera through OpenCV (config.yaml ->
safety_checks -> camera -> source: picamera2 | usb). Only the blocked/too-dark check is used; the old
reference-picture ("camera moved") comparison was removed.
SimCamera (--simulate) draws a fake barn view; the dashboard's test button can cover it.
"""
import numpy as np
 
 
class Camera:
    def __init__(self, cfg):
        c = cfg["safety_checks"]["camera"]
        self.cam, self.kind = None, c.get("source", "picamera2")
        if self.kind == "picamera2":
            from picamera2 import Picamera2
            self.cam = Picamera2()
            self.cam.configure(self.cam.create_still_configuration(main={"size": (640, 480)}))
            self.cam.start()
        else:
            import cv2
            self.cv2 = cv2
            self.cam = cv2.VideoCapture(int(c.get("usb_index", 0)))
 
    def frame(self):
        """Grayscale frame, or None if the camera returned nothing (counts as blocked)."""
        if self.kind == "picamera2":
            rgb = self.cam.capture_array()
            return np.asarray(rgb[..., :3].mean(axis=2), dtype=np.uint8)
        ok, img = self.cam.read()
        return self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY) if ok else None
 
 
class SimCamera(Camera):
    """Fake camera for --simulate. state: ok | covered."""
 
    def __init__(self, cfg):
        self.state = "ok"
        rng = np.random.default_rng(1)
        y, x = np.mgrid[0:480, 0:640]
        self.scene = np.clip(90 + 60 * np.sin(x / 50) * np.cos(y / 70) + (x > 320) * 40, 0, 255)
        self.noise = rng
 
    def _view(self, shift):
        img = np.roll(self.scene, shift, axis=1) + self.noise.normal(0, 4, self.scene.shape)
        return np.clip(img, 0, 255).astype(np.uint8)
 
    def frame(self):
        if self.state == "covered":
            return np.full((480, 640), 4, dtype=np.uint8)
        return self._view(0)
 
