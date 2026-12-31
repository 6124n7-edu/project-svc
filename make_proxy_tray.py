import cv2
import numpy as np

rng = np.random.default_rng(42)
canvas = np.full((600, 900, 3), 235, dtype=np.uint8)  # Light tray background

# Subtle tray texture/noise
noise = rng.normal(0, 4, canvas.shape).astype(np.int16)
canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

# Normal beans (medium brown ellipses)
for cx, cy in [(160, 180), (310, 210), (470, 175), (630, 220), (230, 390), (540, 410)]:
    angle = int(rng.integers(0, 180))
    cv2.ellipse(canvas, (cx, cy), (42, 26), angle, 0, 360, (55, 95, 135), -1)

# Biji Pecah (smaller/broken contours)
for cx, cy in [(740, 170), (390, 420), (710, 420)]:
    cv2.ellipse(canvas, (cx, cy), (20, 13), 25, 0, 360, (60, 100, 140), -1)

# Biji Hitam (very low Value / dark)
for cx, cy in [(140, 430), (810, 300)]:
    cv2.ellipse(canvas, (cx, cy), (38, 24), -15, 0, 360, (12, 16, 22), -1)

cv2.imwrite("proxy_beans.png", canvas)
print("Saved proxy_beans.png")