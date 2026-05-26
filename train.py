import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from sklearn.metrics import classification_report
import os
import json

if not os.path.exists('dataset'):
    print("Error: Please create a 'dataset' folder with 'ai' and 'real' subfolders.")
    exit()

print("Loading dataset (80% training, 20% testing)...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    'dataset', validation_split=0.2, subset="training", seed=123,
    image_size=(128, 128), batch_size=32
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    'dataset', validation_split=0.2, subset="validation", seed=123,
    image_size=(128, 128), batch_size=32
)

normalization_layer = layers.Rescaling(1./255)
train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

print("Building Binary CNN...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid') 
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Training model...")
model.fit(train_dataset, validation_data=val_dataset, epochs=10)

print("Calculating Final Performance Metrics...")
y_true, y_pred = [], []
for x_batch, y_batch in val_dataset:
    preds = model.predict(x_batch, verbose=0)
    y_true.extend(y_batch.numpy())
    y_pred.extend((preds > 0.5).astype(int).flatten())

# Save metrics to a JSON file for the Streamlit app
report_dict = classification_report(y_true, y_pred, target_names=['AI', 'Real'], output_dict=True)

with open('metrics.json', 'w') as f:
    json.dump(report_dict, f)

print("Metrics saved to 'metrics.json'!")

model.save('ai_detector.h5')
print("Model successfully saved as 'ai_detector.h5'!")