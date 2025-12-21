
# Import libraries and modules
import numpy as np
import time
np.random.seed(123)  # for reproducibility

from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import  Dense, Flatten, Dropout, Convolution2D, MaxPooling2D


def affiche(history):
    # summarize history for accuracy
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()
    # summarize history for loss
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()


##################################################
# I - Load pre-shuffled MNIST data train and test sets
##################################################
from tensorflow.keras.datasets.mnist import load_data
# load dataset
# renvoie deux tuples : obtenir des tableaux d'images et labels pour l'ensemble d'entraînement et de test
(X_train, y_train), (X_test, y_test) = load_data()

#Ne conserve que 5% de la base de test et d'entrainement pour accélérer les tests
X_train, pipo, y_train, pipo = train_test_split(X_train, y_train, test_size=0.95)
X_test, pipo, y_test, pipo = train_test_split(X_test, y_test, test_size=0.95)

# Visualisation des 200 premières images de la base d'entrainement, on les affiche en niveaux de gris et en 28x28 pixels
# for i in range(200):
#   plt.subplot(10,20,i+1)
#   plt.imshow(X_train[i,:].reshape([28,28]), cmap='gray')
#   plt.axis('off')
# plt.show()

# Preprocess input data
# ajoute une dimension sur X_train et X_test
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
X_test = X_test.reshape(X_test.shape[0], X_train.shape[1], X_train.shape[2], 1)
# convertit les valeurs en float32 car les reseaux de neurones travailles avec des valeurs flottantes
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
# normalise les valeurs entre 0 et 1
X_train /= 255
X_test /= 255

# Preprocess class labels
# convertit les labels entiers y_train (0..9) en vecteurs "one-hot" de dimension 10 (ex : label 3 -> [0,0,0,1,0,0,0,0,0,0]).
Y_train = tf.keras.utils.to_categorical(y_train, 10)
Y_test = tf.keras.utils.to_categorical(y_test, 10)

# print('X_train shape:', X_train.shape)
# print('Y_train shape:', Y_train.shape)
# print('y_train shape:', y_train.shape)
# print('X_test shape:', X_test.shape)
# print('Y_test shape:', Y_test.shape)  

##################################################
# II - Régression logistiques
##################################################
# II.1. Define model architecture
# Define model architecture
inputs = Input(shape=(28,28,1))
x = inputs

# ---- Première couche de convolution ----
x = Convolution2D(32, (3,3), activation='relu', padding='same')(x)
x = Convolution2D(64, (3,3), activation='relu', padding='same')(x)

# ---- MaxPooling ----
x = MaxPooling2D(pool_size=(3,3), strides=2)(x)

# ---- mis a plat de l'image ----
x=Flatten()(x)
x = Dropout(0.5)(x)
# ---- Couche cachée ----
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
# ---- Seconde couche cachée ----
x = Dense(128, activation='relu')(x)

# ---- Dropout (commenté) ----
x = Dropout(0.5)(x)

outputs=Dense(10, activation='softmax')(x)
model = Model(inputs, outputs)
model.summary()

# # II.2. Apprentissage
lr = 0.03
momentum = 0.9
batch_size = 64
epochs = 30

sgd1= tf.keras.optimizers.SGD(learning_rate=lr)
sgd2= tf.keras.optimizers.SGD(learning_rate=lr, momentum=momentum)

model.compile(loss='categorical_crossentropy', optimizer=sgd2, metrics=['accuracy'])
tps1 = time.time()


history =model.fit(X_train, Y_train, batch_size=batch_size, epochs=epochs, verbose=1,validation_data=(X_test, Y_test))
tps2 = time.time()
#print(history.history.keys())

affiche(history)
print('lr=',lr,'batch_size=',batch_size, 'epochs=',epochs)
print('Temps d apprentissage',tps2 - tps1)

# II.3. Evaluation du modèle
score = model.evaluate(X_test, Y_test, verbose=0)
print('Test loss:', score[0])
print('Test accuracy:', score[1]*100)

y_pred = model.predict(X_test)
y_pred = y_pred.argmax(axis=-1)
print('Confusion Matrix')
print(confusion_matrix(y_test, y_pred))

