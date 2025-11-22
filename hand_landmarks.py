import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands                   #initialize mediapipe hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)           #starts the webcam
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)as hands:
    while True:
        ret, frame = cap.read() #ret means true is retured in opencv, frme holds the actual image data
        if not ret:
            break


        frame = cv2.flip(frame, 1)          #flips the image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:    #stores in results each hand found in frame
            for hand_landmarks in results.multi_hand_landmarks:     #Loops through each detected hand, and uses MediaPipe’s drawing utility to draw all landmark points and connections (bones) onto the frame.
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                
        
        cv2.imshow("Hand Landmarks", frame)
        if cv2.waitKey(1) & 0xFF == 27: #esc to exit
            break


cap.release()
cv2.destroyAllWindows()


#hand_landmarks contains locations (x, y, z) of the 21 points for that hand.

#mp_drawing.draw_landmarks(...) paints the points and connects them in the “hand skeleton” on the video image.
