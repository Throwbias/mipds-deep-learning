# MIPDS motion review

From the repository root in Ubuntu / WSL with Python 3.12:

```bash
python3.12 -m venv .venv-review
source .venv-review/bin/activate
python -m pip install -r live_review/requirements.txt
python -m streamlit run live_review/app.py --server.address localhost
```

Open http://localhost:8501 and click **Analyze sample**, or select a video, choose the visible leg and click **Analyze video**. Use a single-person side view with the hip, knee and ankle in frame. Frame-by-frame inference runs on the local CPU. The first run downloads Google's version 1 Pose Landmarker Lite model (5.8 MB) and, for the built-in example, a sample MP4. Both assets are verified and cached under ~/.cache/mipds. Uploaded clips are processed on the local machine.

The display uses the interior angle between the knee-to-hip and knee-to-ankle vectors in image pixels. A straight leg is approximately 180 degrees in this convention. The selected side stays fixed. Missing, out-of-frame or low-confidence landmarks, degenerate geometry and multiple detected people produce a gap. A valid estimate can still be inaccurate, especially with an oblique camera view. Playback speed depends on CPU and browser rendering.

The demo implements the Milestone 2 pose path. The exercise classifier, language encoder, fusion and generation modules are separate experiments.

Sample footage: FitnessScape, “Squat – exercise demonstration video,” [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via JUMPWORK's MP4 conversion. MIPDS adds the landmark overlay and angle trace.
