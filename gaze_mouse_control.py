import cv2
import time

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Preview", 960, 540)

prev_t = time.time()
inst_fps = 0.0
fps = 0.0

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

    # Display the frame in a window with the FPS
    cv2.imshow("Preview", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key stops stream
        break

    prev_t = curr_t

cap.release()
cv2.destroyAllWindows()