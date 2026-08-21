import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM , Dense
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint


signs = ["Hii", "Hello", "Sorry", "Thankyou", "Yes"]
sequence_length = 30
label_map = {sign: num for num, sign in enumerate(signs)}
print(label_map)

sequences =[]
labels =[]
bad_files = []
for sign in signs:
    for sequence in range(30):
        file_path = os.path.join("data", sign, f"{sequence}.npy")
        try: 
            res = np.load(file_path)
            sequences.append(res)
            labels.append(label_map[sign])
        except Exception as e:
            bad_files.append(file_path)

print("Bad files:", bad_files)
print("Total loaded:", len(sequences))

print("Total sequences loaded:", len(sequences))
print("Total labels:", len(labels))


X = np.array(sequences)
y = to_categorical(labels).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)

print("X shape:", X.shape)
print("y shape:", y.shape)

model = Sequential()
model.add(LSTM(32, return_sequences=True, activation='relu', input_shape=(30,63)))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(len(signs), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

model.summary()

checkpoint = ModelCheckpoint('sign_model.h5', monitor='categorical_accuracy', save_best_only=True, mode='max')

model.fit(X_train, y_train, epochs=100, callbacks=[checkpoint])

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print(f"Test Accuracy: {test_accuracy}")
print("Best model saved successfully!")