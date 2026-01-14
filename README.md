# Motion Detection

Simple motion detection on a video using a running background model (mean/variance) and per-pixel thresholding. Outputs an annotated video and a motion timeline plot.

## What it does

- Reads an input video
- Builds/updates a grayscale background model over time
- Flags pixels as “motion” when they deviate from the background beyond a threshold
- Writes:
  - `output.mp4` (motion-highlighted frames; motion pixels tinted red)
  - `motion_timeline.png` (timestamps where motion is detected)

## Dependencies

- `opencv-python`
- `numpy`
- `matplotlib`

Install:

```bash
pip install opencv-python numpy matplotlib
```

## Usage

```bash
python main.py <path_to_video>
```

## Examples

![output.gif](output.gif)

![motion_timeline.png](motion_timeline.png)