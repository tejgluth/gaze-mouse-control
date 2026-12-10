# Gaze Mouse Control

Control a computer's mouse with your eyes using only a webcam. MediaPipe Face Mesh tracks both irises, a short calibration fits a scikit-learn SVR that maps gaze to screen coordinates, and pyautogui moves the cursor and clicks when your gaze dwells in one spot for 0.8 seconds.

Built in October 2025 as the OpenCV project for my school's Honors AI and Computer Vision course.

## Run it

```sh
python -m venv opencv_env
source opencv_env/bin/activate
pip install -r requirements.txt
python gaze_mouse_control.py
```

Look at each calibration target when it appears. Press Esc to quit.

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
-  Maps gaze vectors (`[Lx, Ly, Rx, Ry]`) to calibrated screen coordinates. Incorporates SVR regression to achieve "smoother" gaze-to-screen mapping. The C and epsilon values were altered to make the regression fit the data while still having a margin around it to make the mapping smoother. The rbf model was since the mapping function isn't a linear relationship. 

### Substitution 3 — Pyautogui Mouse Control
- **Functions used:** `click()`, `moveTo()`, `size()`
-  Controls the mouse position relative to the gaze mapping and clicks when the mouse stays in the same radius for 0.8 seconds, also the size() function was used to find the size of the computer screen the code is run on
