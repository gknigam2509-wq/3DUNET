"""
Train 3D U-Net on BraTS 2019 dataset using cropped 128x128x128 images.

Author: Gaurav Kumar Nigam
Code to train batches of cropped BraTS 2019 images using 3D U-net. 
Please get the data ready and define custom data gnerator using the other files in this directory. 
Images are expected to be 128x128x128x3 npy data (3 corresponds to the 3 channels for test_image_flair, test_image_t1ce, test_image_t2) 
Change the U-net input shape based on your input dataset shape (e.g. if you decide to only se 2 channels or all 4 channels) 
Masks are expected to be 128x128x128x3 npy data (4 corresponds to the 4 classes / labels)
"""

import os
import glob
import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# Keras and segmentation models
import keras
import segmentation_models_3D as sm
from keras.models import load_model
from keras.metrics import MeanIoU

# Custom data generator
from custom_datagen import imageLoader
from simple_3d_unet import simple_unet_model

####################################################
# Paths to dataset
train_img_dir = "BraTS2019_TrainingData/input_data_128/train/images/"
train_mask_dir = "BraTS2019_TrainingData/input_data_128/train/masks/"

val_img_dir = "BraTS2019_TrainingData/input_data_128/val/images/"
val_mask_dir = "BraTS2019_TrainingData/input_data_128/val/masks/"

train_img_list = sorted(os.listdir(train_img_dir))
train_mask_list = sorted(os.listdir(train_mask_dir))
val_img_list = sorted(os.listdir(val_img_dir))
val_mask_list = sorted(os.listdir(val_mask_dir))

num_classes = 4
img_size = (128, 128, 128)
batch_size = 2

####################################################
# Visualize a random image and mask
def visualize_random_sample(img_dir, mask_dir):
    img_list = sorted(os.listdir(img_dir))
    mask_list = sorted(os.listdir(mask_dir))
    idx = random.randint(0, len(img_list) - 1)

    img = np.load(os.path.join(img_dir, img_list[idx]))
    mask = np.argmax(np.load(os.path.join(mask_dir, mask_list[idx])), axis=3)

    n_slice = random.randint(0, img.shape[2] - 1)

    plt.figure(figsize=(12, 8))
    plt.subplot(221)
    plt.imshow(img[:, :, n_slice, 0], cmap='gray')
    plt.title('FLAIR')
    plt.subplot(222)
    plt.imshow(img[:, :, n_slice, 1], cmap='gray')
    plt.title('T1ce')
    plt.subplot(223)
    plt.imshow(img[:, :, n_slice, 2], cmap='gray')
    plt.title('T2')
    plt.subplot(224)
    plt.imshow(mask[:, :, n_slice])
    plt.title('Mask')
    plt.show()

# visualize_random_sample(train_img_dir, train_mask_dir)

####################################################
# Calculate class weights (optional)
def calculate_class_weights(mask_dir):
    columns = ['0', '1', '2', '3']
    df = pd.DataFrame(columns=columns)
    mask_files = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    
    for i, f in enumerate(mask_files):
        mask = np.argmax(np.load(f), axis=3)
        vals, counts = np.unique(mask, return_counts=True)
        counts_dict = {str(v): 0 for v in range(4)}
        counts_dict.update(dict(zip(map(str, vals), counts)))
        df = df.append(counts_dict, ignore_index=True)
    
    label_sums = df.sum()
    total_labels = label_sums.sum()
    class_weights = {i: round(total_labels / (num_classes * label_sums[str(i)]), 2) for i in range(4)}
    return class_weights

class_weights = calculate_class_weights(train_mask_dir)
# Optional: override weights manually
# class_weights = {0:0.25, 1:0.25, 2:0.25, 3:0.25}

####################################################
# Define data generators
train_gen = imageLoader(train_img_dir, train_img_list, train_mask_dir, train_mask_list, batch_size)
val_gen = imageLoader(val_img_dir, val_img_list, val_mask_dir, val_mask_list, batch_size)

# Example to verify generator
# img_batch, mask_batch = train_gen.__next__()

####################################################
# Define model
model = simple_unet_model(
    IMG_HEIGHT=img_size[0],
    IMG_WIDTH=img_size[1],
    IMG_DEPTH=img_size[2],
    IMG_CHANNELS=3,
    num_classes=num_classes
)

# Loss, metrics, optimizer
dice_loss = sm.losses.DiceLoss(class_weights=np.array(list(class_weights.values())))
focal_loss = sm.losses.CategoricalFocalLoss()
total_loss = dice_loss + focal_loss
metrics = ['accuracy', sm.metrics.IOUScore(threshold=0.5)]
optimizer = keras.optimizers.Adam(learning_rate=0.0001)

model.compile(optimizer=optimizer, loss=total_loss, metrics=metrics)
print(model.summary())

####################################################
# Training
steps_per_epoch = len(train_img_list) // batch_size
val_steps = len(val_img_list) // batch_size

history = model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch,
    epochs=100,
    validation_data=val_gen,
    validation_steps=val_steps,
    verbose=1
)

model.save('brats_3d.hdf5')

####################################################
# Plot training curves
def plot_training_curves(history):
    epochs = range(1, len(history.history['loss']) + 1)

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history.history['loss'], 'y', label='Training loss')
    plt.plot(epochs, history.history['val_loss'], 'r', label='Validation loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history.history['accuracy'], 'y', label='Training accuracy')
    plt.plot(epochs, history.history['val_accuracy'], 'r', label='Validation accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

# plot_training_curves(history)

####################################################
# Evaluate Mean IoU on validation batch
test_batch, test_mask_batch = val_gen.__next__()
test_mask_argmax = np.argmax(test_mask_batch, axis=4)
pred_batch = model.predict(test_batch)
pred_batch_argmax = np.argmax(pred_batch, axis=4)

iou_metric = MeanIoU(num_classes=num_classes)
iou_metric.update_state(pred_batch_argmax, test_mask_argmax)
print("Mean IoU:", iou_metric.result().numpy())

####################################################
# Predict and visualize on a single image
def predict_and_visualize(model, img_path, mask_path, slice_idx=55):
    img = np.load(img_path)
    mask = np.argmax(np.load(mask_path), axis=3)
    img_input = np.expand_dims(img, axis=0)
    pred = model.predict(img_input)
    pred_argmax = np.argmax(pred, axis=4)[0]

    plt.figure(figsize=(12, 8))
    plt.subplot(231)
    plt.title('Image')
    plt.imshow(img[:, :, slice_idx, 1], cmap='gray')
    plt.subplot(232)
    plt.title('Ground Truth')
    plt.imshow(mask[:, :, slice_idx])
    plt.subplot(233)
    plt.title('Prediction')
    plt.imshow(pred_argmax[:, :, slice_idx])
    plt.show()

# predict_and_visualize(model, val_img_list[0], val_mask_list[0])
