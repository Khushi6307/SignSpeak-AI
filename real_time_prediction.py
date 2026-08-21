import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

model = load_model("sign_model.h5")
signs = ["Hii", "Hello", "Sorry", "Thankyou", "Yes"]

sequence = []
predictions_history = []

while True:
    ret, frame = cap.read()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    keypoints = []
    hand_detected = False

    if result.multi_hand_landmarks:
        hand_detected = True
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for landmark in hand_landmarks.landmark:
                keypoints.extend([landmark.x, landmark.y, landmark.z])
    else:
        keypoints = [0.0] * 63

    sequence.append(keypoints)
    sequence = sequence[-30:]

    display_text = "No hand detected"

    if len(sequence) == 30 and hand_detected:
        input_data = np.expand_dims(sequence, axis=0)
        prediction = model.predict(input_data, verbose=0)
        confidence = np.max(prediction)
        predicted_sign = signs[np.argmax(prediction)]

        if confidence > 0.7:
            predictions_history.append(predicted_sign)
            predictions_history = predictions_history[-10:]

            most_common = max(set(predictions_history), key=predictions_history.count)
            display_text = f"{most_common} ({confidence:.2f})"
        else:
            display_text = "Unsure..."

    cv2.putText(frame, display_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Sign Prediction", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()