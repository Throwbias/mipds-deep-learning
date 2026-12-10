from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import streamlit as st
from analysis import analyze, cached_asset

st.set_page_config(page_title="MIPDS motion review", layout="wide")
st.title("MIPDS motion review")
st.write(
    "Play the sample or choose a side-view clip. The overlay connects the selected hip, knee and ankle. Missing measurements appear as gaps in the trace."
)
clip = st.file_uploader("Choose a video", type=["mp4", "mov", "webm", "avi"])
side = st.radio(
    "Leg to track (person’s perspective)", ["Right", "Left"], horizontal=True
)
if clip is None:
    st.caption(
        "Sample: FitnessScape’s [weighted squat](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The oblique camera view affects the projected angle."
    )
if st.button("Analyze video" if clip else "Analyze sample", type="primary"):
    preview = st.empty()
    try:
        with TemporaryDirectory() as folder:
            if clip is None:
                path = cached_asset(
                    "sample-squat.mp4",
                    "https://jumpwork.ai/assets/media/sample-squat.mp4",
                    "3d6e87fc8ad3c184ef7bcc6d58db98c09ef582f4db3fc8d5b41c3e93f75850f3",
                )
            else:
                path = Path(folder) / ("input" + Path(clip.name).suffix)
                path.write_bytes(clip.getbuffer())
            count = valid = 0
            with closing(analyze(path, side, sample=clip is None)) as frames:
                for sec, angle, img in frames:
                    if count == 0:
                        start = monotonic() - sec
                    sleep(max(0, min(0.25, start + sec - monotonic())))
                    preview.image(img, channels="BGR", use_container_width=True)
                    count += 1
                    valid += int(angle is not None)
            st.success(
                f"Review complete. {valid} of {count} decoded frames had a measurable {side.lower()} knee angle ({valid/count:.0%})."
            )
    except (ValueError, OSError, RuntimeError) as err:
        st.error(str(err))
