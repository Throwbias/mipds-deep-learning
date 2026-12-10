"""Local VIDEO-mode inference and a synchronized review display."""

from collections import deque
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np

MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
DIGEST = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
SIDE = {"Right": (24, 26, 28), "Left": (23, 25, 27)}
INK, MUTED, MINT, LILAC = (
    (246, 242, 245),
    (178, 169, 170),
    (180, 230, 126),
    (241, 186, 205),
)


def cached_asset(name, url, digest):
    target = Path.home() / ".cache/mipds" / name
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} failed the download integrity check.")
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(target)
    return target


def measure(poses, side, width, height):
    if len(poses) != 1:
        return None, None, "Multiple people" if poses else "No pose detected"
    points = [poses[0][i] for i in SIDE[side]]
    if any(
        min(p.visibility, p.presence) < 0.6 or not (0 <= p.x < 1 and 0 <= p.y < 1)
        for p in points
    ):
        return None, None, "Tracking gap"
    xy = np.array([(p.x * width, p.y * height) for p in points])
    hip, knee, ankle = xy
    u, v = hip - knee, ankle - knee
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1:
        return None, None, "Tracking gap"
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return xy, np.degrees(np.arccos(np.clip(cosine, -1, 1))), "Tracked"


def label(img, value, x, y, size=0.58, color=INK, stroke=1):
    cv2.putText(
        img, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, stroke, cv2.LINE_AA
    )


def display(frame, points, angle, side, status, t, history, sample):
    h, w = frame.shape[:2]
    canvas = np.full((620, 1040, 3), (37, 31, 32), dtype=np.uint8)
    label(canvas, "MIPDS   /   MOTION REVIEW", 28, 38, 0.8, LILAC, 2)
    scale = min(662 / w, 412 / h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = 28 + (662 - width) // 2, 58 + (412 - height) // 2
    canvas[y : y + height, x : x + width] = cv2.resize(frame, (width, height))
    if points is not None:
        pts = np.rint(points * scale + [x, y]).astype(np.int32)
        cv2.polylines(canvas, [pts], False, (42, 35, 37), 7, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, MINT, 3, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas, pt, 6, MINT, -1, cv2.LINE_AA)
    label(canvas, f"{side.upper()} KNEE", 720, 110, 0.7, MUTED)
    label(
        canvas, f"{angle:.0f} deg" if angle is not None else "--", 716, 185, 1.7, INK, 3
    )
    label(canvas, status, 720, 230, 0.73, MINT if angle is not None else LILAC)
    label(canvas, "Projected hip-knee-ankle", 720, 300, 0.58)
    label(canvas, "angle in the camera plane", 720, 327, 0.58)
    label(canvas, f"Video time   {t:0.2f} s", 720, 414, 0.62, MUTED)
    label(canvas, "Knee angle   /   last 6 seconds", 28, 490, 0.58)
    start = max(0, t - 6)
    for degree in (0, 90, 180):
        yy = 574 - round(degree * 68 / 180)
        cv2.line(canvas, (78, yy), (1006, yy), (76, 68, 70), 1)
        label(canvas, str(degree), 28, yy + 5, 0.43, MUTED)
    previous = None
    for sec, val in history:
        if val is None:
            previous = None
            continue
        pt = (78 + round((sec - start) * 928 / 6), 574 - round(val * 68 / 180))
        if previous is not None:
            cv2.line(canvas, previous, pt, LILAC, 2, cv2.LINE_AA)
        else:
            cv2.circle(canvas, pt, 2, LILAC, -1)
        previous = pt
    footer = (
        "Sample footage: FitnessScape / CC BY 3.0   |   MIPDS pose overlay"
        if sample
        else "MIPDS pose overlay"
    )
    label(canvas, footer, 28, 604, 0.43, MUTED)
    return canvas


def analyze(path, side, sample=False):
    vision = mp.tasks.vision
    cap = cv2.VideoCapture(str(path))
    history = deque()
    last = -1
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the clip. Try an H.264 MP4.")
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(
                    cached_asset("pose_landmarker_lite.task", MODEL, DIGEST)
                )
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=2,
        )
        with vision.PoseLandmarker.create_from_options(options) as detector:
            fps = cap.get(cv2.CAP_PROP_FPS)
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                if (
                    not np.isfinite(timestamp)
                    or timestamp < 0
                    or round(timestamp) <= last
                ):
                    if not np.isfinite(fps) or fps <= 0:
                        raise ValueError("This video has unreadable frame timing.")
                    timestamp = max(last + 1, index * 1000 / fps)
                last = round(timestamp)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last
                )
                pts, angle, status = measure(
                    result.pose_landmarks, side, frame.shape[1], frame.shape[0]
                )
                sec = last / 1000
                history.append((sec, angle))
                while history and history[0][0] < sec - 6:
                    history.popleft()
                yield sec, angle, display(
                    frame, pts, angle, side, status, sec, history, sample
                )
                index += 1
            if not index:
                raise ValueError("The clip contains no decodable frames.")
    finally:
        cap.release()
