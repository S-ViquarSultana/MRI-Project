import tensorflow as tf
from keras.models import Model
from keras.layers import Conv2D, Input
import matplotlib.pyplot as plt
import numpy as np
# FSRCNN Model Definition
def FSRCNN(scale_factor=2):
    inputs = Input(shape=(224, 224, 1))
    x = Conv2D(56, (5, 5), activation='relu', padding='same')(inputs)
    x = Conv2D(12, (1, 1), activation='relu', padding='same')(x)
    x = Conv2D(12, (3, 3), activation='relu', padding='same')(x)
    x = Conv2D(56, (1, 1), activation='relu', padding='same')(x)
    x = Conv2D(1, (9, 9), activation='linear', padding='same')(x)
    model = Model(inputs, x)
    return model

# Compile Model
fsrcnn = FSRCNN()
fsrcnn.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])

X_train = np.load('X_train.npy')
X_val = np.load('X_val.npy')

# Training Process
history = fsrcnn.fit(X_train, X_train, epochs=50, batch_size=32, validation_data=(X_val, X_val))

# Plot Accuracy Graph
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
