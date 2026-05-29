# metal_mask_types.py
# Three clinically relevant metal artifact mask generators
# Add these to your simulate_metal_artifacts.py

import numpy as np
import cv2
from scipy.ndimage import binary_dilation


def generate_wide_mask(img_size=256, dilation=6):
    """
    Wide mask — simulates bilateral hip prostheses or large spinal hardware.
    Two large oval shapes separated across the image center,
    mimicking the bilateral implant cross-sections seen in pelvic CT.
    Coverage: typically 20–35% of image.
    """
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    cy   = np.random.randint(img_size//3, 2*img_size//3)
    sep  = np.random.randint(60, 100)
    cx1  = img_size//2 - sep//2
    cx2  = img_size//2 + sep//2
    rx   = np.random.randint(18, 32)
    ry   = np.random.randint(22, 40)
    angle = np.random.uniform(-15, 15)

    cv2.ellipse(mask, (cx1, cy), (rx, ry), angle, 0, 360, 255, -1)
    cv2.ellipse(mask, (cx2, cy), (rx, ry), angle, 0, 360, 255, -1)

    # Connect with a bar if implants are close (like a cross-bar connector)
    if sep < 80:
        cv2.rectangle(
            mask,
            (cx1 + rx, cy - 4),
            (cx2 - rx, cy + 4),
            255, -1
        )

    mask = binary_dilation(
        mask > 0, iterations=dilation
    ).astype(np.uint8) * 255

    return mask


def generate_alternating_lines_mask(img_size=256, dilation=4):
    """
    Alternating lines mask — directly mimics beam hardening streak artifacts.
    Parallel bright/dark streaks radiate from a central metal object
    at a random angle, matching the characteristic star-burst pattern
    seen in CT around dense metal implants.
    Coverage: typically 15–30% of image.
    """
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    cx   = np.random.randint(img_size//3, 2*img_size//3)
    cy   = np.random.randint(img_size//3, 2*img_size//3)
    base_angle = np.random.uniform(0, 180)

    # Number of streak directions (real CT has 180/detector_spacing streaks)
    n_directions = np.random.randint(4, 8)
    streak_width = np.random.randint(3, 6)

    for i in range(n_directions):
        theta = np.radians(base_angle + i * (180 / n_directions))
        dx = np.cos(theta)
        dy = np.sin(theta)
        length = img_size

        # Draw streak in both directions from center
        for direction in [1, -1]:
            x1 = int(cx + direction * dx * length)
            y1 = int(cy + direction * dy * length)
            cv2.line(mask, (cx, cy), (x1, y1), 255, streak_width)

    # Add the central metal object
    r = np.random.randint(8, 16)
    cv2.circle(mask, (cx, cy), r, 255, -1)

    mask = binary_dilation(
        mask > 0, iterations=dilation
    ).astype(np.uint8) * 255

    return mask


def generate_expanded_mask(img_size=256, dilation=10):
    """
    Expanded mask — simulates large orthopedic plates or dense bilateral
    hardware where beam hardening is severe and the corrupted zone extends
    well beyond the implant boundary.
    The base shape is larger and dilation is more aggressive than standard masks.
    Coverage: typically 25–45% of image.
    """
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    shape = np.random.choice(["large_plate", "large_rod", "large_oval"])

    cx = np.random.randint(img_size//3, 2*img_size//3)
    cy = np.random.randint(img_size//3, 2*img_size//3)

    if shape == "large_plate":
        w = np.random.randint(50, 90)
        h = np.random.randint(10, 20)
        angle = np.random.uniform(-30, 30)
        pts = cv2.boxPoints(((float(cx), float(cy)),
                             (float(w), float(h)),
                             float(angle)))
        pts = np.clip(pts.astype(np.int32), 0, img_size - 1)
        cv2.fillPoly(mask, [pts], 255)

    elif shape == "large_rod":
        length = np.random.randint(80, 130)
        thick  = np.random.randint(8, 14)
        angle  = np.random.uniform(-45, 45)
        x1 = int(cx + length/2 * np.cos(np.radians(angle)))
        y1 = int(cy + length/2 * np.sin(np.radians(angle)))
        x2 = int(cx - length/2 * np.cos(np.radians(angle)))
        y2 = int(cy - length/2 * np.sin(np.radians(angle)))
        x1,y1 = np.clip(x1,0,img_size-1), np.clip(y1,0,img_size-1)
        x2,y2 = np.clip(x2,0,img_size-1), np.clip(y2,0,img_size-1)
        cv2.line(mask, (x1, y1), (x2, y2), 255, thick)

    elif shape == "large_oval":
        rx = np.random.randint(25, 45)
        ry = np.random.randint(35, 55)
        cv2.ellipse(mask, (cx, cy), (rx, ry),
                    np.random.uniform(0, 180), 0, 360, 255, -1)

    # Aggressive dilation — extended artifact zone
    mask = binary_dilation(
        mask > 0, iterations=dilation
    ).astype(np.uint8) * 255

    return mask


# ── Usage example ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from PIL import Image

    os.makedirs("D:/project/mask_type_samples", exist_ok=True)

    generators = {
        "wide":             generate_wide_mask,
        "alternating_lines":generate_alternating_lines_mask,
        "expanded":         generate_expanded_mask,
    }

    np.random.seed(42)
    for name, fn in generators.items():
        for i in range(3):
            mask = fn()
            coverage = (mask > 0).sum() / (256 * 256) * 100
            print(f"{name} sample {i}: coverage = {coverage:.1f}%")
            Image.fromarray(mask).save(
                f"D:/project/mask_type_samples/{name}_{i}.png"
            )

    print("\nSaved sample masks to D:/project/mask_type_samples/")
    print("Open them to visually verify before using in evaluation.")