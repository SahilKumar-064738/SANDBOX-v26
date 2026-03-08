import cv2
import mediapipe as mp
import copy
import itertools
import time
import collections
from tensorflow import keras
import numpy as np
import pandas as pd
import string
import threading

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.70   # Minimum confidence to accept a prediction
STABILITY_FRAMES     = 20     # Frames a sign must be stable before registering
COOLDOWN_FRAMES      = 15     # Frames to wait after registering a letter
MAX_LINE_LEN         = 38     # Chars per display line in sentence panel
HISTORY_SIZE         = 6      # Recent accepted letters shown

# TTS (optional – gracefully disabled if pyttsx3 not installed)
TTS_ENABLED = False
try:
    import pyttsx3
    _tts_engine = pyttsx3.init()
    _tts_engine.setProperty('rate', 150)
    TTS_ENABLED = True
except Exception:
    pass

def speak_async(text):
    if not TTS_ENABLED or not text.strip():
        return
    def _speak():
        try:
            _tts_engine.say(text)
            _tts_engine.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_speak, daemon=True).start()

# ─────────────────────────────────────────────
# MODEL & LABELS
# ─────────────────────────────────────────────
model    = keras.models.load_model("model.h5")
alphabet = ['1','2','3','4','5','6','7','8','9'] + list(string.ascii_uppercase)

# ─────────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────────
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands          = mp.solutions.hands

# ─────────────────────────────────────────────
# LANDMARK HELPERS
# ─────────────────────────────────────────────
def calc_landmark_list(image, landmarks):
    h, w = image.shape[:2]
    return [
        [min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)]
        for lm in landmarks.landmark
    ]

def pre_process_landmark(landmark_list):
    tmp = copy.deepcopy(landmark_list)
    base_x, base_y = tmp[0]
    for pt in tmp:
        pt[0] -= base_x
        pt[1] -= base_y
    flat = list(itertools.chain.from_iterable(tmp))
    mx = max(map(abs, flat)) or 1
    return [v / mx for v in flat]

# ─────────────────────────────────────────────
# DRAWING UTILITIES
# ─────────────────────────────────────────────
def blend_rect(img, x1, y1, x2, y2, color, alpha=0.65):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_progress_bar(img, x, y, w, h, progress, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (50, 50, 55), -1)
    if progress > 0:
        cv2.rectangle(img, (x, y), (x + int(w * min(progress, 1.0)), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (100, 100, 110), 1)

def confidence_color(conf):
    if conf >= 0.85:
        return (60, 220, 80)
    elif conf >= 0.70:
        return (0, 190, 255)
    else:
        return (40, 80, 230)

def wrap_text(text, max_len):
    lines = []
    while len(text) > max_len:
        lines.append(text[:max_len])
        text = text[max_len:]
    lines.append(text)
    return lines

# ─────────────────────────────────────────────
# UI RENDERING
# ─────────────────────────────────────────────
PANEL_BG   = (22, 22, 32)
TEXT_DIM   = (150, 150, 165)
TEXT_LIGHT = (230, 230, 245)
ACCENT     = (255, 190, 50)

def draw_ui(img, label, confidence, stability_ratio, sentence,
            letter_history, fps, paused, show_help, tts_available):
    H, W = img.shape[:2]

    # ── TOP BAR ──────────────────────────────────────────────────────
    blend_rect(img, 0, 0, W, 60, PANEL_BG, alpha=0.80)
    cv2.line(img, (0, 60), (W, 60), (60, 60, 80), 1)

    cv2.putText(img, f"FPS {fps:4.0f}", (14, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_DIM, 1)
    cv2.putText(img, "Indian Sign Language Detector", (W//2 - 190, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_LIGHT, 2)
    if paused:
        cv2.putText(img, "PAUSED", (W - 110, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 150, 255), 2)

    # ── LEFT PREDICTION PANEL ────────────────────────────────────────
    PW, PH = 250, 200
    px, py = 10, H - PH - 10
    blend_rect(img, px, py, px + PW, py + PH, PANEL_BG, alpha=0.82)
    cv2.rectangle(img, (px, py), (px + PW, py + PH), (60, 60, 80), 1)

    if label:
        col = confidence_color(confidence)
        # Big letter
        cv2.putText(img, label, (px + 18, py + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 4.5, col, 7)
        # Confidence
        cv2.putText(img, "Confidence", (px + 14, py + 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_DIM, 1)
        draw_progress_bar(img, px + 14, py + 124, PW - 28, 12, confidence, col)
        cv2.putText(img, f"{confidence*100:.1f}%", (px + PW - 55, py + 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        # Stability
        cv2.putText(img, "Stability", (px + 14, py + 156),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_DIM, 1)
        draw_progress_bar(img, px + 14, py + 162, PW - 28, 9,
                          stability_ratio, (80, 160, 255))
    else:
        cv2.putText(img, "No hand", (px + 30, py + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 105), 2)
        cv2.putText(img, "detected", (px + 30, py + 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 105), 2)

    # Recent letters
    cv2.putText(img, "Recent:", (px + 14, py + 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_DIM, 1)
    hist_str = "  ".join(list(letter_history)) or "-"
    cv2.putText(img, hist_str, (px + 70, py + 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 210, 255), 1)

    # ── SENTENCE PANEL (bottom right) ────────────────────────────────
    sx, sy = 275, H - 130
    sw     = W - 285
    blend_rect(img, sx, sy, sx + sw, H - 10, PANEL_BG, alpha=0.82)
    cv2.rectangle(img, (sx, sy), (sx + sw, H - 10), (60, 60, 80), 1)

    cv2.putText(img, "Sentence", (sx + 10, sy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_DIM, 1)

    disp = (sentence if sentence else "_")
    lines = wrap_text(disp, MAX_LINE_LEN)
    for i, line in enumerate(lines[-3:]):
        cv2.putText(img, line, (sx + 10, sy + 46 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT_LIGHT, 2)

    # ── HELP OVERLAY ─────────────────────────────────────────────────
    if show_help:
        keys = [
            ("SPACE",    "Add space to sentence"),
            ("BKSP",     "Delete last character"),
            ("C",        "Clear sentence"),
            ("S",        "Speak sentence (TTS)" + ("" if tts_available else " [unavailable]")),
            ("L",        "Toggle hand landmarks"),
            ("P",        "Pause / Resume detection"),
            ("H",        "Hide this help"),
            ("ESC / Q",  "Quit"),
        ]
        hx, hy = W - 310, 70
        box_h  = len(keys) * 24 + 40
        blend_rect(img, hx, hy, hx + 300, hy + box_h, (12, 12, 22), alpha=0.92)
        cv2.rectangle(img, (hx, hy), (hx + 300, hy + box_h), (80, 80, 100), 1)
        cv2.putText(img, "KEYBOARD SHORTCUTS", (hx + 30, hy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, ACCENT, 1)
        for i, (k, v) in enumerate(keys):
            yy = hy + 42 + i * 24
            cv2.putText(img, f"[{k}]", (hx + 8,  yy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 200, 255), 1)
            cv2.putText(img, v,        (hx + 95, yy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 210), 1)
    else:
        cv2.putText(img, "[H] Help", (W - 95, H - 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_DIM, 1)

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def main():
    global sentence, paused, show_landmarks, show_help

    sentence       = ""
    paused         = False
    show_landmarks = True
    show_help      = False

    letter_history = collections.deque(maxlen=HISTORY_SIZE)
    stability_buf  = collections.deque(maxlen=STABILITY_FRAMES)
    cooldown       = 0
    fps_buf        = collections.deque(maxlen=30)
    prev_t         = time.time()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    with mp_hands.Hands(
            model_complexity=0,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6) as hands:

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Empty camera frame – skipping.")
                continue

            image = cv2.flip(image, 1)

            # FPS
            now = time.time()
            fps_buf.append(1.0 / max(now - prev_t, 1e-6))
            prev_t = now
            fps = float(np.mean(fps_buf))

            # Hand detection
            image.flags.writeable = False
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            image.flags.writeable = True

            label      = None
            confidence = 0.0

            if not paused and results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                landmark_list = calc_landmark_list(image, hand_landmarks)
                pre_proc      = pre_process_landmark(landmark_list)
                df            = pd.DataFrame([pre_proc])

                predictions   = model.predict(df, verbose=0)[0]
                pred_idx      = int(np.argmax(predictions))
                confidence    = float(predictions[pred_idx])
                label         = alphabet[pred_idx] if confidence >= CONFIDENCE_THRESHOLD else None

                if show_landmarks:
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())

                # Stability gating
                stability_buf.append(label if label else "")
                if cooldown > 0:
                    cooldown -= 1
                elif (len(stability_buf) == STABILITY_FRAMES
                      and len(set(stability_buf)) == 1
                      and stability_buf[0] != ""):
                    accepted = stability_buf[0]
                    sentence += accepted
                    letter_history.append(accepted)
                    stability_buf.clear()
                    cooldown = COOLDOWN_FRAMES
                    print(f"[+] '{accepted}'  →  \"{sentence}\"")
            else:
                stability_buf.clear()

            stability_ratio = (
                len([x for x in stability_buf if x]) / STABILITY_FRAMES
                if stability_buf else 0.0
            )

            draw_ui(image, label, confidence, stability_ratio,
                    sentence, letter_history, fps,
                    paused, show_help, TTS_ENABLED)

            cv2.imshow("Indian Sign Language Detector", image)

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord('q')):
                break
            elif key == ord(' '):
                sentence += ' '
                print("[SPACE]")
            elif key == 8 or key == 127:      # Backspace
                sentence = sentence[:-1]
            elif key == ord('c'):
                sentence = ''
                letter_history.clear()
                stability_buf.clear()
                print("[CLEARED]")
            elif key == ord('s'):
                print(f"[SPEAK] \"{sentence}\"")
                speak_async(sentence)
            elif key == ord('l'):
                show_landmarks = not show_landmarks
            elif key == ord('p'):
                paused = not paused
                stability_buf.clear()
                cooldown = 0
                print(f"[{'PAUSED' if paused else 'RESUMED'}]")
            elif key == ord('h'):
                show_help = not show_help

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n── Final sentence ──\n{sentence}\n")

if __name__ == "__main__":
    main()
