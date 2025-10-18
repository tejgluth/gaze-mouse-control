import cv2
import time
import numpy as np
import mediapipe as mp
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pyautogui as auto

auto.FAILSAFE = True  # moving mouse to top-left aborts (safety, I think it's the default setting but just in case)
auto.PAUSE = 0  # no added delay on each call so mouse quickly follows eye

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60) #sets fps
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

SCREEN_W, SCREEN_H = auto.size() #gets screen size

cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Preview", 960, 540)

prev_t = time.time()
inst_fps = 0.0
fps = 0.0

def draw_iris_centers(frame_bgr, face_mesh):
    frame_h, frame_w = frame_bgr.shape[:2]

    #convert to rbg
    (b, g, r) = cv2.split(frame_bgr)
    frame_rgb = cv2.merge([r, g, b])
    result = face_mesh.process(frame_rgb)

    #stop early if no face is found
    if not result.multi_face_landmarks:
        return False, None, None

    #get landmarks for only first face
    lm = result.multi_face_landmarks[0].landmark

    #select landmark indices for left and right irises
    r_index = [468, 469, 470, 471, 472]
    l_index = [473, 474, 475, 476, 477]

    #convert coordinates into pixel positions
    r_points = []
    for i in r_index:
        r_points.append([lm[i].x * frame_w, lm[i].y * frame_h])
    r_points = np.array(r_points, dtype=np.float32)
    
    #float32 is opencv standard
    l_points = []
    for i in l_index:
        l_points.append([lm[i].x * frame_w, lm[i].y * frame_h])
    l_points = np.array(l_points, dtype=np.float32)

    if np.any(np.isnan(r_points)) or np.any(np.isnan(l_points)):
        return False, None, None
        #this happens when the phone camera is used so I have to return false and retry with the computer camera

    #approximates left and right pupil centers
    r_center = r_points.mean(axis=0)
    l_center = l_points.mean(axis=0)

    #draw two circles to show the iris centers
    cv2.circle(frame_bgr, (int(l_center[0]), int(l_center[1])), 5, (0, 255, 0), -1)
    cv2.circle(frame_bgr, (int(r_center[0]), int(r_center[1])), 5, (0, 255, 0), -1)

    return True, tuple(l_center), tuple(r_center)

#its not a real 3d vector, it just takes positions of the iris in the camera and returns a list of the normalized iris positions
#in the future I could try to create it from the position of the iris inside the eye using other landmarks around the eyelid
#by using iris relation the the eye it would be more accurate during head movements, but the current model works decently for still heads
def build_gaze_vector(left_xy, right_xy, frame_size):
    w, h = frame_size
    Lx, Ly = left_xy[0] / w, left_xy[1] / h
    Rx, Ry = right_xy[0] / w, right_xy[1] / h
    return np.array([Lx, Ly, Rx, Ry], dtype=np.float32)


CAL_GRID = [
    (0.1, 0.1), (0.45, 0.1), (0.9, 0.1),
    (0.1, 0.45), (0.45, 0.45), (0.9, 0.45),
    (0.1, 0.9), (0.45, 0.9), (0.9, 0.9)
]


def calibrate(cap, face_mesh, screen_w, screen_h, settle_sec=0.50, sample_sec=1.50, min_conf_frames=20):
    cv2.namedWindow("Calibration!", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Calibration!", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    intro = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    cv2.putText(intro, "Follow the white dots with your eyes closely.", (100, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imshow("Calibration!", intro)
    cv2.waitKey(2500)  # show message for 2.5 seconds
    
    vectors = []  #list of averaged gaze vectors for each calibration point
    targets = []  #list of corresponding screen coordinates per calibration point

    for (nx, ny) in CAL_GRID:  #(nx, ny) are the normalized coordinates
        pixelX = int(nx * screen_w)
        pixelY = int(ny * screen_h)
        deltaTime = time.time()
        while time.time() - deltaTime < settle_sec:
            _ = cap.read()  #doesn't do anything with the frame, just reads it to keep camera active
            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (pixelX, pixelY), 16, (255, 255, 255), -1)
            cv2.circle(canvas, (pixelX, pixelY), 16, (0, 0, 0), 2)
            cv2.imshow("Calibration!", canvas)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC key press aborts calibration
                cv2.destroyWindow("Calibration")
                raise SystemExit #end programs execution

        samples = []
        deltaTime = time.time()
        while time.time() - deltaTime < sample_sec:
            isOk, frame = cap.read()
            if not isOk:
                continue

            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (pixelX, pixelY), 16, (255, 255, 255), -1) #draw circle
            cv2.circle(canvas, (pixelX, pixelY), 16, (0, 0, 0), 2) #draw the outline
            cv2.imshow("Calibration!", canvas)
            cv2.waitKey(1)

            iris_ok, left_xy, right_xy = draw_iris_centers(frame, face_mesh)
            if not iris_ok:
                continue

            gaze_vector = build_gaze_vector(left_xy, right_xy, (frame.shape[1], frame.shape[0]))
            samples.append(gaze_vector)

        if len(samples) < min_conf_frames:
            print("Only {}".format(len(samples)))
            continue

        arr = np.stack(samples, axis=0)
        f_avg = arr.mean(axis=0)

        vectors.append(f_avg)
        targets.append([pixelX, pixelY])

    cv2.destroyWindow("Calibration!")

    #create training data arrays
    X = np.array(vectors, dtype=np.float32)
    Y = np.array(targets, dtype=np.float32)

    svr_x = make_pipeline(
        StandardScaler(), #normalizes input data and balances distribution (makes model less biased or distorted)
        SVR(kernel='rbf', C=200, gamma='auto', epsilon=0.2) #nonlinear regression model with decently high C to fit training data closely
        #also the auto controns influence of each training point and the epsilon allows small deviations in predictions to make the curve smooth
    )
    svr_y = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=200, gamma='auto', epsilon=0.2)
    )
    #makes two different models for horizontal and vertical mapping
    svr_x.fit(X, Y[:, 0]) #the Y[:, 0] just takes all the X coordinates of the calibration dots
    svr_y.fit(X, Y[:, 1]) #this second argument takes all the Y coordinates of the calibration dots

    print("Calibration finished!")
    return svr_x, svr_y

#class to control the clicking
class DwellClick:
    def __init__(self, dwell_time=0.6, radius_px=40, cooldown=0.8):
        self.dwell_time = dwell_time
        self.radius = radius_px
        self.cooldown = cooldown
        self.anchor = None
        self.start_t = None
        self.last_click_t = 0.0

    def update(self, x, y, now):
        #x and y are current predicted gaze coordinates and now is the current time
        if now - self.last_click_t < self.cooldown:
            self.anchor = (x, y)
            self.start_t = now
            return False
        #controls cooldown so user can't click for that period

        #initializes anchor if it's first time going through the loop
        if self.anchor is None:
            self.anchor = (x, y)
            self.start_t = now
            return False

        ax, ay = self.anchor
        dist = ((x - ax) ** 2 + (y - ay) ** 2) ** 0.5 #distance formula!

        if dist > self.radius:
            self.anchor = (x, y)
            self.start_t = now
            return False

        if (now - self.start_t) >= self.dwell_time:
            self.last_click_t = now
            self.anchor = (x, y)
            self.start_t = now
            return True
        #check if dwell time passed to return true and mark a click

        return False
        
        #only returns True to trigger a click or False to not trigger one


svr_x, svr_y = calibrate(cap, face_mesh, SCREEN_W, SCREEN_H)

dwell = DwellClick(dwell_time=0.6, radius_px=60, cooldown=0.8)

DEADZONE = 8.0  # pixels
last_px, last_py = SCREEN_W / 2, SCREEN_H / 2 #positions at the start for placeholders

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    curr_t = time.time()
    dt = curr_t - prev_t
    fps = 1.0 / dt

    cv2.putText(frame, "FPS: {:.0f} ".format(fps), (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "Move your eyes to move the mouse, and keep gaze steady to click", (100, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    iris_worked, lc, rc = draw_iris_centers(frame, face_mesh)
    if iris_worked:
        f = build_gaze_vector(lc, rc, (frame.shape[1], frame.shape[0]))
        pred_x = float(svr_x.predict(f.reshape(1, -1))[0]) #changes shape bc predict function expects a 2D array
        pred_y = float(svr_y.predict(f.reshape(1, -1))[0]) #[0] returns the value as a number, instead of the array with one element
        cv2.putText(frame, "Gaze Map Prediction: ({:.0f},{:.0f})".format(pred_x, pred_y),
                    (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        #first clamps coordinates so it doesnt go off screen and so it doesnt trigger the failsafe if not on purpose
        pred_x = max(0, min(SCREEN_W - 1, pred_x))
        pred_y = max(0, min(SCREEN_H - 1, pred_y))
        dx = pred_x - last_px  #change in predicted gaze position
        dy = pred_y - last_py
        #if change is within the distance of the deadzone, dont move the mouse to prevent super unstable mouse movement
        if (dx * dx + dy * dy) ** 0.5 >= DEADZONE:
            last_px, last_py = pred_x, pred_y

        auto.moveTo(last_px, last_py, duration=0)

        now = time.time()
        if dwell.update(last_px, last_py, now):
            auto.click()

    cv2.imshow("Preview", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

    prev_t = curr_t

cap.release()
cv2.destroyAllWindows()