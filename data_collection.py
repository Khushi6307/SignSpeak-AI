import cv2
import mediapipe as mp
import numpy as np
import os

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands = 1)
mp_drawing = mp.solutions.drawing_utils


sign_name = "Yes"
save_path = f"data/{sign_name}"
sequence_length = 30

#create a folder

os.makedirs(save_path, exist_ok= True)

for sequence in range(30):
    keypoints = []

    for frame_num in range(sequence_length):
        ret, frame = cap.read()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        frame_keypoints = []   #temporary data of frame

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                for landmark in hand_landmarks.landmark:
                    frame_keypoints.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_keypoints = [0.0] * 63

        keypoints.append(frame_keypoints)
  
        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) == ord('q'):
            break
    np.save(f"{save_path}/{sequence}.npy", keypoints)

    