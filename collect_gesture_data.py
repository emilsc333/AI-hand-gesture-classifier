import cv2
import mediapipe as mp
import csv


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
gesture_label = None
csv_file = open('gesture_data.csv','a', newline='')
csv_writer = csv.writer(csv_file)


cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    static_image_mode = False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5

)as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)



        cv2.imshow("Gesture Data Collection", frame)
        k = cv2.waitKey(1)

        if 48 <= k <= 57:
             gesture_label = chr(k)

        elif 97 <= k <= 122:
            gesture_label = chr(k)


        if gesture_label and results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]
            row = [gesture_label]
            for pt in hand.landmark:
                row += [pt.x, pt.y, pt.z]

            csv_writer.writerow(row)
            print(f'Saved: {gesture_label}, {row[1:4]}...')


            gesture_label = None


        if k == 27:
            break

cap.release()
cv2.destroyAllWindows()
csv_file.close()








        
