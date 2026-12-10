"""Live ASL prediction from your webcam with MediaPipe, plus recording of your own labelled samples.

Install once (inside .venv):
    pip install mediapipe opencv-python

Run:
    python -m src.prediction.live_predict                      # validation-selected model (SVM)
    python -m src.prediction.live_predict --model logistic_regression
    python -m src.prediction.live_predict --label A            # also record samples of the letter A

Keys in the video window:
    q          quit
    SPACE      (with --label) save the current hand as one sample
    r          (with --label) start/stop continuous recording, about 5 samples per second

Saved samples go to data/my_samples/<LABEL>/<LABEL>_<time>.csv in the SAME format as the dataset
(Landmark,X,Y,Z; 21 rows), so src.prediction.test_my_samples can score every model on them.
"""
import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path
import numpy as np
import joblib
from src.common import MODELS, RESULTS, SAMPLES, MODEL_NAMES, pipeline_path



# ---------- MediaPipe: works with the classic "solutions" API and with the newer "tasks" API ----------
class HandTracker:
    TASK_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'

    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        self.kind = None
        if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'hands'):
            self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                                  min_detection_confidence=0.6, min_tracking_confidence=0.5)
            self.draw = mp.solutions.drawing_utils
            self.conn = mp.solutions.hands.HAND_CONNECTIONS
            self.kind = 'solutions'
        else:
            task = MODELS / 'hand_landmarker.task'
            if not task.exists():
                print('Downloading MediaPipe hand model (about 8 MB, first run only)...')
                try:
                    import urllib.request
                    urllib.request.urlretrieve(self.TASK_URL, task)
                except Exception as exc:
                    raise SystemExit(f'Could not download the hand model ({exc}).\nDownload it in your browser from:\n  '
                                     f'{self.TASK_URL}\nand save it as models/hand_landmarker.task.')
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            options = vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(task)),
                                                   running_mode=vision.RunningMode.VIDEO, num_hands=1,
                                                   min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
            self.hands = vision.HandLandmarker.create_from_options(options)
            self.kind = 'tasks'
            self.last_ts = -1

    def landmarks(self, rgb):
        """Return a (21, 3) array of normalised x, y, z, or None if no hand is visible."""
        if self.kind == 'solutions':
            res = self.hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            hand = res.multi_hand_landmarks[0]
            return np.array([[p.x, p.y, p.z] for p in hand.landmark]), hand
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self.last_ts = max(self.last_ts + 1, int(time.monotonic() * 1000))   # must strictly increase
        res = self.hands.detect_for_video(image, self.last_ts)
        if not res.hand_landmarks:
            return None, None
        hand = res.hand_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in hand]), hand

    def draw_hand(self, frame, hand, points):
        import cv2
        if self.kind == 'solutions':
            self.draw.draw_landmarks(frame, hand, self.conn)
            return
        h, w = frame.shape[:2]
        for x, y, _ in points:
            cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)


# ---------- model ----------
def load_model(name):
    if name is None:
        name = json.loads((RESULTS / 'selection.json').read_text())['model']
    return name, joblib.load(pipeline_path(name))


def top_three(model, vector):
    row = vector.reshape(1, -1)
    if hasattr(model, 'predict_proba') and hasattr(model.named_steps['model'], 'predict_proba'):
        scores, kind = model.predict_proba(row)[0], 'prob'
    else:
        scores, kind = model.decision_function(row)[0], 'score'
    order = np.argsort(-scores)[:3]
    return [(str(model.classes_[i]), float(scores[i])) for i in order], kind


def save_sample(points, label):
    folder = SAMPLES / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{label}_{time.time_ns()}.csv'
    lines = ['Landmark,X,Y,Z'] + [f'{i},{float(x)!r},{float(y)!r},{float(z)!r}' for i, (x, y, z) in enumerate(points)]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=list(MODEL_NAMES), help='default: the validation-selected model')
    p.add_argument('--camera', type=int, default=0, help='webcam index (try 1 if 0 does not open)')
    p.add_argument('--label', help='letter you are signing; enables SPACE / r recording')
    p.add_argument('--smooth', type=int, default=8, help='frames in the majority vote shown as "stable"')
    a = p.parse_args()

    import cv2
    name, model = load_model(a.model)
    tracker = HandTracker()
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if hasattr(cv2, 'CAP_DSHOW') else cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open camera {a.camera}. Close other apps using it, or try --camera 1.')
    recent, recording, saved, last_save = deque(maxlen=max(1, a.smooth)), False, 0, 0.0
    print(f'Model: {name}  |  MediaPipe API: {tracker.kind}  |  press q to quit')
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror view, like a selfie camera
        points, hand = tracker.landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lines = [f'model: {name}']
        if points is None:
            recent.clear()
            lines.append('no hand detected')
        else:
            tracker.draw_hand(frame, hand, points)
            top, kind = top_three(model, points.ravel())
            recent.append(top[0][0])
            stable, votes = Counter(recent).most_common(1)[0]
            cv2.putText(frame, stable, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 200, 255), 6)
            lines.append(f'stable: {stable} ({votes}/{len(recent)} frames)')
            lines += [f'{lab}: {s:.2f} ({kind})' for lab, s in top]
            if a.label and recording and time.time() - last_save > 0.2:
                save_sample(points, a.label); saved += 1; last_save = time.time()
        if a.label:
            lines.append(f"recording {a.label}: {'ON' if recording else 'off'} | saved {saved}")
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (20, 150 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('ASL live prediction (q to quit)', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if a.label and key == ord(' ') and points is not None:
            print('saved', save_sample(points, a.label)); saved += 1
        if a.label and key == ord('r'):
            recording = not recording
    cap.release()
    cv2.destroyAllWindows()
    if saved:
        print(f'Saved {saved} samples of {a.label} in {SAMPLES / a.label}')


if __name__ == '__main__':
    main()
