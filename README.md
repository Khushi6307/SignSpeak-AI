# SignSpeak AI 🤟

**Real-Time Indian Sign Language (ISL) Recognition System**

SignSpeak AI detects Indian Sign Language hand gestures through a webcam and converts them into text in real time — aiming to make communication easier between the deaf/mute community and others.

---

## What it does

1. Captures hand movements through a webcam
2. Detects 21 hand landmarks using MediaPipe
3. Feeds the movement sequence into an LSTM model
4. Displays the predicted sign as text on screen

Currently recognizes 5 ISL signs: **Hii, Hello, Sorry, Thank You, Yes** — with plans to expand the vocabulary.

---

## Tech Stack

- **Python 3.11**
- **OpenCV** – webcam and video handling
- **MediaPipe** – hand landmark detection
- **TensorFlow / Keras (LSTM)** – gesture classification
- **NumPy**, **scikit-learn**

---

## Project Structure

```
SignSpeak-AI/
├── data/                        # Collected gesture data (.npy files)
├── hand_tracking_test.py        # Basic hand tracking
├── data_collection.py           # Records gesture sequences
├── train_model.py               # Trains the LSTM model
├── real_time_prediction.py      # Live webcam prediction
├── sign_model.h5                # Trained model
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
git clone https://github.com/Khushi6307/SignSpeak-AI.git
cd SignSpeak-AI

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

python real_time_prediction.py
```

---

## Current Results

- Trained on ~150 gesture sequences across 5 signs
- Test accuracy: ~80%
- Actively expanding the dataset for better accuracy and more signs

---

## Roadmap

- [x] Real-time hand tracking
- [x] Gesture data collection
- [x] LSTM-based sign classification
- [ ] Larger vocabulary (using INCLUDE ISL dataset)
- [ ] Text-to-Speech output
- [ ] Two-way communication support

---

## Team

- **Khushi Sharma** ([GitHub](https://github.com/Khushi6307))
- **Jeetu Singh**
- **Devansh Dev Dwivedi**

---

## Acknowledgements

- [MediaPipe](https://developers.google.com/mediapipe) by Google
- [ISLRTC](https://islrtc.nic.in/) for authentic ISL reference signs
- [INCLUDE ISL Dataset](https://www.kaggle.com/datasets/kaushikyh/indian-sign-language-words-with-landmarks) on Kaggle
