import cv2
import time
import numpy as np
import mediapipe as mp

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Preview", 960, 540)

prev_t = time.time()
inst_fps = 0.0
fps = 0.0

def draw_iris_centers(frame_bgr, face_mesh):
    image_h, image_w = frame_bgr.shape[:2]
    #convert to rbg
    (b, g, r) = cv2.split(frame_bgr)
    frame_rgb = cv2.merge([r, g, b])
    result = face_mesh.process(frame_rgb)
    #stop early if no face is found
    if not result.multi_face_landmarks:
        return False, None, None
    
    #get landmarks for only first face
    lm = result.multi_face_landmarks[0].landmark
    
    #select landmark idices for left and right irises
    r_index = [468, 469, 470, 471, 472]
    l_index = [473, 474, 475, 476, 477]

    #convert coordinates into pixel positions
    r_points = []
    for i in r_index:
        r_points.append([lm[i].x * image_w, lm[i].y * image_h])
    r_points = np.array(r_points, dtype=np.float32)
    #float32 is opencv standard
    l_points = []
    for i in l_index:
        l_points.append([lm[i].x * image_w, lm[i].y * image_h])
    l_points = np.array(l_points, dtype=np.float32)


    if np.any(np.isnan(r_points)) or np.any(np.isnan(l_points)):
        return False, None, None
    
    #approximates left and right pupil centers
    r_center = r_points.mean(axis=0)
    l_center = l_points.mean(axis=0)

    #draw two circles to show the iris centers
    cv2.circle(frame_bgr, (int(l_center[0]), int(l_center[1])), 5, (0,255,0), -1)
    cv2.circle(frame_bgr, (int(r_center[0]), int(r_center[1])), 5, (0,255,0), -1)

    return True, tuple(l_center), tuple(r_center)


while True:
    ret, frame = cap.read()

    #If the frame was not read then break the loop
    if not ret:
        print("Failed to read frame.")
        break

    #calculate FPS
    curr_t = time.time()
    dt = curr_t-prev_t
    fps = 1.0/dt

    cv2.putText(frame, "FPS: {:.0f} ".format(fps), (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    iris_worked, lc, rc = draw_iris_centers(frame, face_mesh)
    status = "Iris OK" if iris_worked else "No face/iris"

    # Display the frame in a window with the FPS
    cv2.imshow("Preview", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key stops stream
        break

    prev_t = curr_t

cap.release()
cv2.destroyAllWindows()