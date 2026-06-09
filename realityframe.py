"""
RealityFrame - Interactive dimensional portal with hand gesture controls.

Gestures
--------
  * Frame (both hands form a rectangle) -> open a live "portal" into another reality
  * Pinch (thumb + index together)      -> cycle through reality filters
  * Fist  (closed hand)                 -> spawn translucent clones of you

Keyboard
--------
  q : quit
  h : toggle hand-landmark overlay
  n : manually cycle reality (same effect as a pinch)

Runs fully locally with pre-trained MediaPipe Hands + OpenCV. No cloud, no training.
"""

import math
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# --------------------------------------------------------------------------- #
#  Reality filters  (each takes a BGR frame and returns a BGR frame)
# --------------------------------------------------------------------------- #
def filter_normal(frame):
    """No effect."""
    return frame


def filter_vintage(frame):
    """Warm 'old movie' sepia tone with a soft vignette."""
    # Sepia matrix arranged for BGR channel order.
    sepia = np.array([[0.131, 0.534, 0.272],
                      [0.168, 0.686, 0.349],
                      [0.189, 0.769, 0.393]])
    out = cv2.transform(frame, sepia)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Vignette: brightest in the centre, darker at the edges.
    h, w = out.shape[:2]
    kx = cv2.getGaussianKernel(w, w / 2.0)
    ky = cv2.getGaussianKernel(h, h / 2.0)
    mask = ky @ kx.T
    mask = mask / mask.max()
    out = (out * mask[:, :, np.newaxis]).astype(np.uint8)
    return out


def filter_thermal(frame):
    """Heat-map / thermal-camera look."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def filter_sketch(frame):
    """Pencil-sketch effect using the classic colour-dodge trick."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def filter_ghost(frame):
    """Ethereal, semi-transparent ghost look (no background capture needed)."""
    blurred = cv2.GaussianBlur(frame, (21, 21), 0)
    ghost = cv2.addWeighted(frame, 0.5, blurred, 0.5, 30)  # soft glow + brighten
    ghost = ghost.astype(np.float32)
    ghost[:, :, 0] *= 1.3   # boost blue  -> cold, spectral tint
    ghost[:, :, 2] *= 0.8   # reduce red
    return np.clip(ghost, 0, 255).astype(np.uint8)


REALITIES = [
    ("Normal", filter_normal),
    ("Vintage Cinematic", filter_vintage),
    ("Thermal Spectral", filter_thermal),
    ("Sketch Reality", filter_sketch),
    ("Ghost Mode", filter_ghost),
]


# --------------------------------------------------------------------------- #
#  Gesture detection
# --------------------------------------------------------------------------- #
class GestureDetector:
    """Wraps MediaPipe Hands and turns landmarks into simple gesture booleans."""

    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )

    def process(self, rgb_frame):
        return self.hands.process(rgb_frame)

    @staticmethod
    def fingers_up(lm, handedness_label):
        """Return [thumb, index, middle, ring, pinky] as 1 (up) / 0 (down)."""
        fingers = []

        # Thumb: compare tip (4) and IP (3) on the x-axis; direction depends on hand.
        if handedness_label == "Right":
            fingers.append(1 if lm[4].x < lm[3].x else 0)
        else:
            fingers.append(1 if lm[4].x > lm[3].x else 0)

        # Other fingers: tip is "up" when it sits above its PIP joint (smaller y).
        for tip in (8, 12, 16, 20):
            fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)

        return fingers

    def detect_pinch(self, lm, label):
        """Thumb + index tips close together, with the middle finger still up.

        Requiring the middle finger up disambiguates a pinch from a fist.
        Distance is normalised by hand size so it works at any camera distance.
        """
        d = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
        hand_size = math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y)
        if hand_size == 0:
            return False
        fingers = self.fingers_up(lm, label)
        return d < 0.4 * hand_size and fingers[2] == 1

    def detect_fist(self, lm, label):
        """All four fingers curled down (thumb ignored for robustness)."""
        f = self.fingers_up(lm, label)
        return f[1] == 0 and f[2] == 0 and f[3] == 0 and f[4] == 0

    def detect_frame(self, results, w, h):
        """Both hands held in an L-shape -> return the framed rectangle (px) or None."""
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return None
        if len(results.multi_hand_landmarks) != 2:
            return None

        pts = []
        for hlm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handed.classification[0].label
            lm = hlm.landmark
            f = self.fingers_up(lm, label)
            # Framing hand: index extended, middle/ring/pinky curled.
            if not (f[1] == 1 and f[2] == 0 and f[3] == 0 and f[4] == 0):
                return None
            pts.append((lm[8].x * w, lm[8].y * h))   # index tip
            pts.append((lm[4].x * w, lm[4].y * h))   # thumb tip

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

    def close(self):
        self.hands.close()


# --------------------------------------------------------------------------- #
#  Visual effects
# --------------------------------------------------------------------------- #
def spawn_clones(frame, num_clones=2):
    """Overlay translucent, horizontally-shifted copies that mirror your motion."""
    h, w = frame.shape[:2]
    result = frame.copy()
    offsets = [int(w * 0.12), -int(w * 0.12), int(w * 0.24), -int(w * 0.24)]
    for i in range(num_clones):
        dx = offsets[i % len(offsets)]
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        clone = cv2.warpAffine(frame, M, (w, h))
        result = cv2.addWeighted(result, 1.0, clone, 0.4, 0)
    return result


def draw_portal(output, rect, filter_func, t):
    """Apply another reality inside the framed rectangle and draw a glowing border."""
    h, w = output.shape[:2]
    x1, y1, x2, y2 = rect
    x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h))
    if x2 - x1 < 20 or y2 - y1 < 20:        # ignore tiny/degenerate regions
        return output

    roi = output[y1:y2, x1:x2]
    output[y1:y2, x1:x2] = filter_func(roi)

    pulse = int(127 + 127 * math.sin(t * 6.0))   # animated glow
    cv2.rectangle(output, (x1, y1), (x2, y2), (pulse, 0, 255), 4)
    cv2.rectangle(output, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 0, pulse), 2)
    cv2.putText(output, "PORTAL", (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return output


def draw_hud(output, reality_name, active, fps):
    """Draw the top status bar, FPS and current gesture activity."""
    h, w = output.shape[:2]
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, output, 0.5, 0, output)

    cv2.putText(output, f"Reality: {reality_name}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(output, f"{fps:4.1f} FPS", (w - 120, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    status = "  |  ".join(active) if active else "Gesture: Frame / Pinch / Fist"
    cv2.putText(output, status, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# --------------------------------------------------------------------------- #
#  Main loop
# --------------------------------------------------------------------------- #
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("ERROR: Could not open the webcam. Is it connected / not in use?")
        return

    detector = GestureDetector()
    current = 0                 # index into REALITIES
    prev_pinch = False          # for rising-edge detection
    last_cycle = 0.0            # cooldown timestamp
    show_landmarks = False
    prev_time = time.time()
    fps = 0.0

    print("RealityFrame is running. Keys:  q=quit  h=landmarks  n=cycle reality")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Failed to read a frame from the webcam.")
                break

            frame = cv2.flip(frame, 1)          # mirror -> feels natural
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = detector.process(rgb)

            # ---- read gestures (gracefully handles 0, 1 or 2 hands) ----
            pinch_now = fist_now = False
            if results.multi_hand_landmarks and results.multi_handedness:
                for hlm, handed in zip(results.multi_hand_landmarks,
                                       results.multi_handedness):
                    label = handed.classification[0].label
                    lm = hlm.landmark
                    if detector.detect_pinch(lm, label):
                        pinch_now = True
                    if detector.detect_fist(lm, label):
                        fist_now = True

            portal_rect = detector.detect_frame(results, w, h)

            # ---- pinch cycles realities (rising edge + 0.6s cooldown) ----
            now = time.time()
            if pinch_now and not prev_pinch and (now - last_cycle) > 0.6:
                current = (current + 1) % len(REALITIES)
                last_cycle = now
            prev_pinch = pinch_now

            # ---- render the current reality ----
            name, filt = REALITIES[current]
            output = filt(frame)
            if output is frame:                 # own the buffer for in-place edits
                output = output.copy()

            active = []
            if portal_rect is not None:
                _, peek_filt = REALITIES[(current + 1) % len(REALITIES)]
                output = draw_portal(output, portal_rect, peek_filt, now)
                active.append("FRAME -> Portal")
            if fist_now:
                output = spawn_clones(output, 2)
                active.append("FIST -> Clones")
            if pinch_now:
                active.append("PINCH -> Cycle")

            if show_landmarks and results.multi_hand_landmarks:
                for hlm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        output, hlm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())

            # ---- smoothed FPS ----
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            draw_hud(output, name, active, fps)
            cv2.imshow("RealityFrame", output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('h'):
                show_landmarks = not show_landmarks
            elif key == ord('n'):
                current = (current + 1) % len(REALITIES)

    except KeyboardInterrupt:
        pass
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()