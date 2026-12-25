# How to run ScalpTrack

Run these commands from the repository root in PowerShell.

## One-time setup

Install Python 3.11, then create the environment and install dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Quick run

Start the app, then open <http://localhost:8501> and upload a photo. See the [capture guide](#how-to-take-scalp-photos) below.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Run from the terminal with your own image path.

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --image "path\to\photo.jpg"
```

For the experimental blend, use `scripts/predict_regrouped.py` with the same `--image` argument.

The shipped app is ready after setup. See the [development workflows](docs/development_workflows.md) for dataset import, training, and experiments.

## How to take scalp photos

- **Take 2 or 3 photos of the same area.** Start with a wider photo that shows where the area is on the scalp. Take a close-up with the camera facing the area directly. Add a slight side angle if hair hides part of the area. In Streamlit, choose **Compare angles** and upload 2 or 3 photos together. ScalpTrack shows independent results and quality warnings for each view.
- **Use even lighting.** Try indirect daylight or a diffuse lamp. Avoid direct flash, glare, and deep shadows. Retake the photo if the scalp looks washed out, too dark, or blurry.
- **Keep the camera setup consistent.** Use the same phone or camera and lens for repeat photos. Avoid digital zoom and filters. Move close enough for the scalp to fill most of the close-up while staying in sharp focus. Measure and record the lens-to-scalp distance for each view, and repeat that distance for follow-up photos. The project has no validated fixed capture distance.
- **Calibrate only for physical measurements.** Normal uploads need no camera calibration, and apparent hair width is shown in pixels. For research measurements in micrometres, use a documented scale from a calibration target in the same plane as the measured area, captured with the same camera, lens, distance, and resolution. The CLI takes that scale as `--pixel-scale-um` along with `--scale-source`. Separate phone angles cannot provide calibrated depth. [Stereo capture protocol](docs/stereo_data_policy.md)
