[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/rgnQFwDS)
# OpenCV-Project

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
