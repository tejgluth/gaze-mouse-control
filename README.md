# Gaze Mouse Control

Control a computer's mouse with your eyes using only a webcam. OpenCV and MediaPipe Face Mesh track both irises, a short calibration fits an SVR regression (scikit-learn) that maps gaze to screen coordinates, and pyautogui moves the cursor and clicks when your gaze dwells in one spot for 0.6 seconds.

Built in October 2025 as the OpenCV project for my school's Honors AI and Computer Vision course.

**This project is finished. Work now continues in [EyeCom](https://github.com/tejgluth/EyeCom)**, low-cost AR glasses that let people with ALS type and communicate with their eyes.

## Run it

You need a webcam and Python 3.9 to 3.12. Newer Python versions won't work, because the project uses MediaPipe's `mp.solutions` API, which was removed after the pinned 0.10.21 release.

```sh
python3.12 -m venv opencv_env
source opencv_env/bin/activate
pip install -r requirements.txt
python gaze_mouse_control.py
```

On macOS, allow your terminal app under both **Camera** and **Accessibility** in System Settings → Privacy & Security. Without Accessibility the cursor won't move or click. Restart the terminal after changing either one.

1. Look at each of the 9 white dots until the next one appears. This takes about 20 seconds.
2. Look around to move the cursor. Hold your gaze in one spot for 0.6 seconds to click.
3. To quit, press Esc with the preview window focused, or push the mouse into any corner of the screen.

## Limitations

- Keep your head still after calibrating. The mapping uses where your irises are in the camera frame, not where they are within your eyes, so moving your head shifts the cursor. If it drifts, restart to recalibrate.
- Clicks are real. Close anything you don't want clicked before you start.
- It works best with even lighting on your face and the camera at eye level.

## How it works

### Chapter 3 — Loading, Displaying, and Saving Images
- **Functions used:** `cv2.namedWindow`, `cv2.imshow`, `cv2.waitKey`, `cv2.resizeWindow`
-  Used throughout the project to display live video frames, calibration points, and debugging overlays.

### Chapter 5 — Drawing
- **Functions used:** `cv2.circle`, `cv2.putText`
-  Used to visualize detected iris centers, draw calibration targets, and display on-screen FPS and gaze coordinates.

### Chapter 6 — Image Processing (Color and Channels)
- **Functions used:** `cv2.split`, `cv2.merge`
-  Used to convert camera input from BGR to RGB order for MediaPipe processing. 

### Substitution 1 — MediaPipe Face Mesh
- **Functions used:** `mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)`
-  Detects over 468 face landmarks, including precise iris coordinates, which have specific landmarks.

### Substitution 2 — Scikit-learn SVR Regression
- **Functions used:** `make_pipeline(StandardScaler(), SVR(...))`, `.fit()`, `.predict()`
-  Maps gaze vectors (`[Lx, Ly, Rx, Ry]`) to calibrated screen coordinates. Incorporates SVR regression to achieve "smoother" gaze-to-screen mapping. The C, gamma and epsilon values were altered to make the regression fit the data while still having a margin around it to make the mapping smoother. The rbf kernel was used since the mapping function isn't a linear relationship. 

### Substitution 3 — Pyautogui Mouse Control
- **Functions used:** `click()`, `moveTo()`, `size()`
-  Controls the mouse position relative to the gaze mapping and clicks when the mouse stays in the same radius for 0.6 seconds, also the size() function was used to find the size of the computer screen the code is run on
