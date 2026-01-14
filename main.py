import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse

def update_background_model(img, state, time_ms):
    previous_mean = state["mean_img"]
    state["mean_img"] = state["alpha"] * state["mean_img"] + (1 - state["alpha"]) * img
    state["var_img"] = state["alpha"] * (state["var_img"] + (state["mean_img"] - previous_mean)**2) + (1 - state["alpha"]) * (img - state["mean_img"])**2
    state["time"] = time_ms
    return state

def threshold_frame(img, state, timestamps):
    sigma_cam_local = state.get("sigma_cam", 0.02)
    diff = np.abs(img - state["mean_img"])
    threshold_value = state["K"] * np.maximum(np.sqrt(state["var_img"]), sigma_cam_local)
    mask = diff > threshold_value
    count = np.count_nonzero(mask)
    if count > 0.001 * img.size:
        timestamps.append(state["time"])
    return mask, timestamps

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Simple motion detection via background modeling.")
    parser.add_argument(
        "video",
        help="Path to input video file (e.g., test.mp4)"
    )
    args = parser.parse_args()

    # ====================================
    # Load video and initialize variables
    # ====================================
    video = args.video
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("Error opening video")
        exit()

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, first_frame = cap.read()
    if not ret:
        print("Could not read first frame")
        cap.release()
        exit()

    # ====================================
    # Initialize background model
    # ====================================
    img0 = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sigma_cam = 0.02
    mean_img = img0.copy()
    var_img = sigma_cam * np.ones_like(img0)

    state_initial = {
        "alpha": 0.99,
        "sigma_cam": sigma_cam,
        "mean_img": mean_img,
        "var_img": var_img,
        "K": 2.0,
        "time": 0
    }
    state = state_initial.copy()

    timestamps = []

    out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*"avc1"), int(fps), (width, height))

    # ====================================
    # Process video frames
    # ====================================
    i = 0
    current_color = first_frame
    while True:
        if current_color is None:
            break

        img = cv2.cvtColor(current_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        time_ms = (i / fps) * 1000.0

        thresh_mask, timestamps = threshold_frame(img, state, timestamps)
        state = update_background_model(img, state, time_ms)

        # Mark red channel where motion detected
        red = current_color[:, :, 2]
        red[thresh_mask] = 255
        current_color[:, :, 2] = red
        out.write(current_color)

        i += 1
        if i >= N:
            break
        ret, current_color = cap.read()
        if not ret:
            break

    cap.release()
    out.release()

    timestamps_arr = np.array(timestamps)

    # ====================================
    # Plot motion timeline
    # ====================================
    plt.figure(figsize=(10, 5))
    if len(timestamps_arr) > 0:
        plt.plot(timestamps_arr / 1000.0, np.zeros_like(timestamps_arr), 'ro')
    plt.xlim([0, N / fps])
    plt.title('Detected motion')
    plt.xlabel('Time (s)')
    plt.yticks([])
    plt.savefig('motion_timeline.png')
    plt.close()
