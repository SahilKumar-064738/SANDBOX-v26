## Indian Sign Language Detection using Mediapipe

Real-time ISL (Indian Sign Language) gesture recognizer using MediaPipe hand landmarks
and a trained Keras classifier.

![All gestures covered by project](images/allGestures.png)

---

### Requirements

- Python 3.6+
- tensorflow / keras
- mediapipe
- opencv-python
- numpy, pandas
- pyttsx3 *(optional – enables text-to-speech)*

Install with:
```
pip install -r requirements.txt
```

---

### Running

```
python isl_detection.py
```

---

### Features

| Feature | Description |
|---|---|
| Real-time sign recognition | Classifies ISL hand signs via webcam |
| Stability gating | A sign must be held steady for ~20 frames before it registers (prevents flickering) |
| Confidence threshold | Predictions below 70% are ignored |
| Sentence builder | Accepted letters accumulate into a sentence shown on screen |
| Letter history bar | Shows the last 6 accepted letters |
| Confidence & stability bars | Live progress bars for each metric |
| FPS counter | Shows live processing speed |
| Text-to-speech | Press **S** to speak the current sentence (requires pyttsx3) |
| Pause / Resume | Press **P** to freeze detection |
| Toggle landmarks | Press **L** to show/hide the hand skeleton overlay |
| Keyboard shortcuts | Full set of hotkeys for sentence editing |

---

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `SPACE` | Add space to sentence |
| `BACKSPACE` | Delete last character |
| `C` | Clear sentence |
| `S` | Speak sentence (TTS) |
| `L` | Toggle hand landmarks |
| `P` | Pause / Resume |
| `H` | Show / hide help overlay |
| `ESC` / `Q` | Quit |

---

### File Descriptions

- `isl_detection.py` — Main real-time detection script
- `dataset_keypoint_generation.py` — Converts the Kaggle ISL image dataset to 42 landmarks
- `keypoint.csv` — Pre-computed landmarks for all training images
- `ISL_classifier.ipynb` — Model training notebook
- `model.h5` — Trained classifier

---

### How It Works

1. Webcam frames are captured and flipped for a mirror view.
2. MediaPipe extracts 21 hand landmarks (x, y) per frame → 42 values.
3. Landmarks are normalized relative to the wrist joint.
4. The normalised vector is fed to the Keras classifier which outputs per-class probabilities.
5. If the top prediction exceeds the confidence threshold **and** stays stable for 20 consecutive frames, the letter is accepted and appended to the sentence.
