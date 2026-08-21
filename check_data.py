import numpy as np

data = np.load("data/Hello/0.npy", allow_pickle=True)
print(data.shape)
print(data)