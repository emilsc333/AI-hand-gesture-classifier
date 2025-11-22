import cv2
import mediapipe as mp
import numpy as np
import joblib


clf = joblib.load('gesture_classifier_model.pkl')

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils



gesture_names = {       # gesture mapping
    '1':'STOP',
    '2':'GUN',
    '3':'PEACE',
    '4':'FIST',
    '5':'THUMBS UP'

}

cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)


        predict_label = None


        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)




            landmark_list = []
            for pt in hand.landmark:
                landmark_list += [pt.x, pt.y, pt.z]

            feature = np.array(landmark_list).reshape(1, -1)
            predict_label = clf.predict(feature)[0]

            gesture = gesture_names.get(predict_label, "Unknown")
            cv2.putText(frame, f'Gesture: {gesture}', (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


            cv2.imshow("Live Gesture Prediction", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

cap.release()
cv2.distroyAllWindows()
