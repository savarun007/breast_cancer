# # # # import tensorflow as tf
# # # # from tensorflow.keras.models import Model
# # # # from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# # # # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # # # import numpy as np
# # # # import matplotlib.pyplot as plt
# # # # import cv2
# # # # import os
# # # # import zipfile

# # # # # --- Configuration ---
# # # # IMG_SIZE = (128, 128)
# # # # BATCH_SIZE = 32
# # # # EPOCHS = 15
# # # # DATASET_PATH = 'Dataset_BUSI_with_GT'

# # # # # --- 1. Data Preparation ---

# # # # def download_and_extract_dataset():
# # # #     """
# # # #     This function is a placeholder to guide the user.
# # # #     It simulates downloading and extracting the dataset.
# # # #     You should replace this with the actual dataset path.
# # # #     """
# # # #     print("--- Data Setup ---")
# # # #     if not os.path.exists(DATASET_PATH):
# # # #         print(f"'{DATASET_PATH}' directory not found.")
# # # #         print("Please download the 'Breast Ultrasound Images Dataset' from Kaggle or another source.")
# # # #         print("Then, extract it and make sure the folder is named 'Dataset_BUSI_with_GT' in the same directory as this script.")
        
# # # #         # As an example, we'll create a dummy structure.
# # # #         # In a real scenario, you would not do this.
# # # #         print("Creating a dummy directory structure for demonstration purposes...")
# # # #         os.makedirs(os.path.join(DATASET_PATH, 'benign'), exist_ok=True)
# # # #         os.makedirs(os.path.join(DATASET_PATH, 'malignant'), exist_ok=True)
# # # #         os.makedirs(os.path.join(DATASET_PATH, 'normal'), exist_ok=True)
# # # #         print("\nPlease place your image files in the corresponding subdirectories.")
# # # #         # Create a dummy file to prevent errors on the first run
# # # #         with open(os.path.join(DATASET_PATH, 'benign', 'placeholder.txt'), 'w') as f: f.write('dummy')
# # # #         with open(os.path.join(DATASET_PATH, 'malignant', 'placeholder.txt'), 'w') as f: f.write('dummy')
# # # #         with open(os.path.join(DATASET_PATH, 'normal', 'placeholder.txt'), 'w') as f: f.write('dummy')

# # # #     else:
# # # #         print(f"Dataset found at '{DATASET_PATH}'.")

# # # # download_and_extract_dataset()


# # # # # Create data generators for training and validation
# # # # # We use data augmentation for the training data to improve model robustness.
# # # # train_datagen = ImageDataGenerator(
# # # #     rescale=1./255,
# # # #     rotation_range=20,
# # # #     width_shift_range=0.2,
# # # #     height_shift_range=0.2,
# # # #     shear_range=0.2,
# # # #     zoom_range=0.2,
# # # #     horizontal_flip=True,
# # # #     fill_mode='nearest',
# # # #     validation_split=0.2  # We'll use 20% of the data for validation
# # # # )

# # # # # The validation generator should not have augmentation, only rescaling.
# # # # validation_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# # # # try:
# # # #     train_generator = train_datagen.flow_from_directory(
# # # #         DATASET_PATH,
# # # #         target_size=IMG_SIZE,
# # # #         batch_size=BATCH_SIZE,
# # # #         class_mode='categorical',
# # # #         subset='training',
# # # #         color_mode='rgb' # Grad-CAM works better with 3 channels
# # # #     )

# # # #     validation_generator = validation_datagen.flow_from_directory(
# # # #         DATASET_PATH,
# # # #         target_size=IMG_SIZE,
# # # #         batch_size=BATCH_SIZE,
# # # #         class_mode='categorical',
# # # #         subset='validation',
# # # #         color_mode='rgb'
# # # #     )
# # # #     print("\nData generators created successfully.")
# # # #     print("Class indices:", train_generator.class_indices)
# # # # except Exception as e:
# # # #     print(f"\nError creating data generators: {e}")
# # # #     print("Please ensure the dataset directory is set up correctly with subfolders for each class.")
# # # #     exit() # Exit if data is not loaded correctly

# # # # # --- 2. Model Building ---
# # # # def build_model(input_shape, num_classes):
# # # #     """Builds a simple CNN for classification."""
# # # #     inputs = Input(shape=input_shape)
    
# # # #     # Convolutional blocks
# # # #     x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
# # # #     x = MaxPooling2D((2, 2))(x)
    
# # # #     x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
# # # #     x = MaxPooling2D((2, 2))(x)
    
# # # #     # This is the last convolutional layer we will use for Grad-CAM
# # # #     x = Conv2D(128, (3, 3), activation='relu', padding='same', name='last_conv_layer')(x)
# # # #     x = MaxPooling2D((2, 2))(x)
    
# # # #     # Fully connected layers
# # # #     x = Flatten()(x)
# # # #     x = Dense(128, activation='relu')(x)
# # # #     x = Dropout(0.5)(x)
# # # #     outputs = Dense(num_classes, activation='softmax')(x)
    
# # # #     model = Model(inputs, outputs)
    
# # # #     model.compile(optimizer='adam',
# # # #                   loss='categorical_crossentropy',
# # # #                   metrics=['accuracy'])
# # # #     return model

# # # # # Get model input shape and number of classes from the generator
# # # # input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
# # # # num_classes = len(train_generator.class_indices)

# # # # model = build_model(input_shape, num_classes)
# # # # model.summary()


# # # # # --- 3. Model Training ---
# # # # print("\n--- Starting Model Training ---")
# # # # history = model.fit(
# # # #     train_generator,
# # # #     steps_per_epoch=train_generator.samples // BATCH_SIZE,
# # # #     validation_data=validation_generator,
# # # #     validation_steps=validation_generator.samples // BATCH_SIZE,
# # # #     epochs=EPOCHS
# # # # )
# # # # print("--- Model Training Finished ---")

# # # # # --- 4. Grad-CAM Implementation ---

# # # # def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
# # # #     """Generates a Grad-CAM heatmap."""
# # # #     # Create a model that maps the input image to the activations
# # # #     # of the last conv layer as well as the output predictions
# # # #     grad_model = Model(
# # # #         model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
# # # #     )

# # # #     # Use GradientTape to compute the gradient of the top predicted
# # # #     # class with respect to the activations of the last conv layer
# # # #     with tf.GradientTape() as tape:
# # # #         last_conv_layer_output, preds = grad_model(img_array)
# # # #         if pred_index is None:
# # # #             pred_index = tf.argmax(preds[0])
# # # #         class_channel = preds[:, pred_index]

# # # #     # This is the gradient of the output neuron (top predicted or chosen)
# # # #     # with regard to the output feature map of the last conv layer
# # # #     grads = tape.gradient(class_channel, last_conv_layer_output)

# # # #     # This is a vector where each entry is the mean intensity of the gradient
# # # #     # over a specific feature map channel
# # # #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# # # #     # We multiply each channel in the feature map array
# # # #     # by "how important this channel is" with regard to the top predicted class
# # # #     last_conv_layer_output = last_conv_layer_output[0]
# # # #     heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
# # # #     heatmap = tf.squeeze(heatmap)

# # # #     # For visualization, we normalize the heatmap between 0 and 1
# # # #     # and apply ReLU.
# # # #     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
# # # #     return heatmap.numpy()

# # # # def superimpose_gradcam(img, heatmap, alpha=0.4):
# # # #     """Superimposes the heatmap on the original image."""
# # # #     # Resize heatmap to match image dimensions
# # # #     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
# # # #     # Convert heatmap to RGB
# # # #     heatmap = np.uint8(255 * heatmap)
# # # #     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
# # # #     # Convert original image to uint8
# # # #     img = np.uint8(255 * img)
    
# # # #     # Superimpose the heatmap
# # # #     superimposed_img = heatmap * alpha + img
# # # #     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

# # # #     return superimposed_img

# # # # # --- 5. Visualization ---
# # # # print("\n--- Generating Grad-CAM Visualization ---")

# # # # # Get a single image from the validation set
# # # # x, y = next(validation_generator)
# # # # sample_image = x[0]
# # # # true_label_index = np.argmax(y[0])
# # # # class_names = list(train_generator.class_indices.keys())
# # # # true_label_name = class_names[true_label_index]


# # # # # Preprocess image for the model
# # # # img_array = np.expand_dims(sample_image, axis=0)

# # # # # Make a prediction
# # # # preds = model.predict(img_array)
# # # # predicted_class_index = np.argmax(preds[0])
# # # # predicted_class_name = class_names[predicted_class_index]


# # # # print(f"True Label: {true_label_name}")
# # # # print(f"Predicted Label: {predicted_class_name} with confidence {preds[0][predicted_class_index]:.2f}")


# # # # # Generate heatmap
# # # # last_conv_layer_name = "last_conv_layer"
# # # # heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# # # # # Superimpose heatmap on image
# # # # superimposed_img = superimpose_gradcam(sample_image, heatmap)


# # # # # Display the results
# # # # plt.figure(figsize=(12, 5))

# # # # plt.subplot(1, 3, 1)
# # # # plt.imshow(sample_image)
# # # # plt.title(f"Original Image\nTrue: {true_label_name}\nPred: {predicted_class_name}")
# # # # plt.axis('off')

# # # # plt.subplot(1, 3, 2)
# # # # plt.imshow(heatmap)
# # # # plt.title("Grad-CAM Heatmap")
# # # # plt.axis('off')

# # # # plt.subplot(1, 3, 3)
# # # # plt.imshow(superimposed_img)
# # # # plt.title("Superimposed Image")
# # # # plt.axis('off')

# # # # plt.tight_layout()
# # # # plt.show()






# # # import tensorflow as tf
# # # from tensorflow.keras.models import Model
# # # from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# # # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # # from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# # # import numpy as np
# # # import matplotlib.pyplot as plt
# # # import cv2
# # # import os
# # # import zipfile

# # # # --- Configuration ---
# # # IMG_SIZE = (128, 128)
# # # BATCH_SIZE = 32
# # # EPOCHS = 50 # Increased epochs for better training
# # # DATASET_PATH = 'Dataset_BUSI_with_GT'

# # # # --- 1. Data Preparation ---

# # # def download_and_extract_dataset():
# # #     """
# # #     This function is a placeholder to guide the user.
# # #     It simulates downloading and extracting the dataset.
# # #     You should replace this with the actual dataset path.
# # #     """
# # #     print("--- Data Setup ---")
# # #     if not os.path.exists(DATASET_PATH):
# # #         print(f"'{DATASET_PATH}' directory not found.")
# # #         print("Please download the 'Breast Ultrasound Images Dataset' from Kaggle or another source.")
# # #         print("Then, extract it and make sure the folder is named 'Dataset_BUSI_with_GT' in the same directory as this script.")
        
# # #         # As an example, we'll create a dummy structure.
# # #         # In a real scenario, you would not do this.
# # #         print("Creating a dummy directory structure for demonstration purposes...")
# # #         os.makedirs(os.path.join(DATASET_PATH, 'benign'), exist_ok=True)
# # #         os.makedirs(os.path.join(DATASET_PATH, 'malignant'), exist_ok=True)
# # #         os.makedirs(os.path.join(DATASET_PATH, 'normal'), exist_ok=True)
# # #         print("\nPlease place your image files in the corresponding subdirectories.")
# # #         # Create a dummy file to prevent errors on the first run
# # #         with open(os.path.join(DATASET_PATH, 'benign', 'placeholder.txt'), 'w') as f: f.write('dummy')
# # #         with open(os.path.join(DATASET_PATH, 'malignant', 'placeholder.txt'), 'w') as f: f.write('dummy')
# # #         with open(os.path.join(DATASET_PATH, 'normal', 'placeholder.txt'), 'w') as f: f.write('dummy')

# # #     else:
# # #         print(f"Dataset found at '{DATASET_PATH}'.")

# # # download_and_extract_dataset()


# # # # Create data generators for training and validation
# # # # We use data augmentation for the training data to improve model robustness.
# # # train_datagen = ImageDataGenerator(
# # #     rescale=1./255,
# # #     rotation_range=20,
# # #     width_shift_range=0.2,
# # #     height_shift_range=0.2,
# # #     shear_range=0.2,
# # #     zoom_range=0.2,
# # #     horizontal_flip=True,
# # #     fill_mode='nearest',
# # #     validation_split=0.2  # We'll use 20% of the data for validation
# # # )

# # # # The validation generator should not have augmentation, only rescaling.
# # # validation_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# # # try:
# # #     train_generator = train_datagen.flow_from_directory(
# # #         DATASET_PATH,
# # #         target_size=IMG_SIZE,
# # #         batch_size=BATCH_SIZE,
# # #         class_mode='categorical',
# # #         subset='training',
# # #         color_mode='rgb' # Grad-CAM works better with 3 channels
# # #     )

# # #     validation_generator = validation_datagen.flow_from_directory(
# # #         DATASET_PATH,
# # #         target_size=IMG_SIZE,
# # #         batch_size=BATCH_SIZE,
# # #         class_mode='categorical',
# # #         subset='validation',
# # #         color_mode='rgb'
# # #     )
# # #     print("\nData generators created successfully.")
# # #     print("Class indices:", train_generator.class_indices)
# # # except Exception as e:
# # #     print(f"\nError creating data generators: {e}")
# # #     print("Please ensure the dataset directory is set up correctly with subfolders for each class.")
# # #     exit() # Exit if data is not loaded correctly

# # # # --- 2. Model Building ---
# # # def build_model(input_shape, num_classes):
# # #     """Builds a deeper CNN for classification to improve accuracy."""
# # #     inputs = Input(shape=input_shape)
    
# # #     # Convolutional blocks
# # #     x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
# # #     x = MaxPooling2D((2, 2))(x)
    
# # #     x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
# # #     x = MaxPooling2D((2, 2))(x)
    
# # #     x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
# # #     x = MaxPooling2D((2, 2))(x)
    
# # #     # Added a new convolutional block to make the model deeper
# # #     x = Conv2D(256, (3, 3), activation='relu', padding='same', name='last_conv_layer')(x)
# # #     x = MaxPooling2D((2, 2))(x)
    
# # #     # Fully connected layers
# # #     x = Flatten()(x)
# # #     x = Dense(256, activation='relu')(x)
# # #     x = Dropout(0.5)(x)
# # #     outputs = Dense(num_classes, activation='softmax')(x)
    
# # #     model = Model(inputs, outputs)
    
# # #     optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
# # #     model.compile(optimizer=optimizer,
# # #                   loss='categorical_crossentropy',
# # #                   metrics=['accuracy'])
# # #     return model

# # # # Get model input shape and number of classes from the generator
# # # input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
# # # num_classes = len(train_generator.class_indices)

# # # model = build_model(input_shape, num_classes)
# # # model.summary()


# # # # --- 3. Model Training ---
# # # print("\n--- Starting Model Training ---")

# # # # Add callbacks for smarter training
# # # # Stop training if validation loss doesn't improve for 10 epochs
# # # early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# # # # Reduce learning rate if validation loss plateaus
# # # reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)


# # # history = model.fit(
# # #     train_generator,
# # #     steps_per_epoch=train_generator.samples // BATCH_SIZE,
# # #     validation_data=validation_generator,
# # #     validation_steps=validation_generator.samples // BATCH_SIZE,
# # #     epochs=EPOCHS,
# # #     callbacks=[early_stopping, reduce_lr] # Use the new callbacks
# # # )
# # # print("--- Model Training Finished ---")

# # # # --- 4. Grad-CAM Implementation ---

# # # def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
# # #     """Generates a Grad-CAM heatmap."""
# # #     # Create a model that maps the input image to the activations
# # #     # of the last conv layer as well as the output predictions
# # #     grad_model = Model(
# # #         model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
# # #     )

# # #     # Use GradientTape to compute the gradient of the top predicted
# # #     # class with respect to the activations of the last conv layer
# # #     with tf.GradientTape() as tape:
# # #         last_conv_layer_output, preds = grad_model(img_array)
# # #         if pred_index is None:
# # #             pred_index = tf.argmax(preds[0])
# # #         class_channel = preds[:, pred_index]

# # #     # This is the gradient of the output neuron (top predicted or chosen)
# # #     # with regard to the output feature map of the last conv layer
# # #     grads = tape.gradient(class_channel, last_conv_layer_output)

# # #     # This is a vector where each entry is the mean intensity of the gradient
# # #     # over a specific feature map channel
# # #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# # #     # We multiply each channel in the feature map array
# # #     # by "how important this channel is" with regard to the top predicted class
# # #     last_conv_layer_output = last_conv_layer_output[0]
# # #     heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
# # #     heatmap = tf.squeeze(heatmap)

# # #     # For visualization, we normalize the heatmap between 0 and 1
# # #     # and apply ReLU.
# # #     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
# # #     return heatmap.numpy()

# # # def superimpose_gradcam(img, heatmap, alpha=0.4):
# # #     """Superimposes the heatmap on the original image."""
# # #     # Resize heatmap to match image dimensions
# # #     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
# # #     # Convert heatmap to RGB
# # #     heatmap = np.uint8(255 * heatmap)
# # #     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
# # #     # Convert original image to uint8
# # #     img = np.uint8(255 * img)
    
# # #     # Superimpose the heatmap
# # #     superimposed_img = heatmap * alpha + img
# # #     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

# # #     return superimposed_img

# # # # --- 5. Visualization ---
# # # print("\n--- Generating Grad-CAM Visualization ---")

# # # # Get a single image from the validation set
# # # x, y = next(validation_generator)
# # # sample_image = x[0]
# # # true_label_index = np.argmax(y[0])
# # # class_names = list(train_generator.class_indices.keys())
# # # true_label_name = class_names[true_label_index]


# # # # Preprocess image for the model
# # # img_array = np.expand_dims(sample_image, axis=0)

# # # # Make a prediction
# # # preds = model.predict(img_array)
# # # predicted_class_index = np.argmax(preds[0])
# # # predicted_class_name = class_names[predicted_class_index]


# # # print(f"True Label: {true_label_name}")
# # # print(f"Predicted Label: {predicted_class_name} with confidence {preds[0][predicted_class_index]:.2f}")


# # # # Generate heatmap
# # # last_conv_layer_name = "last_conv_layer"
# # # heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# # # # Superimpose heatmap on image
# # # superimposed_img = superimpose_gradcam(sample_image, heatmap)


# # # # Display the results
# # # plt.figure(figsize=(12, 5))

# # # plt.subplot(1, 3, 1)
# # # plt.imshow(sample_image)
# # # plt.title(f"Original Image\nTrue: {true_label_name}\nPred: {predicted_class_name}")
# # # plt.axis('off')

# # # plt.subplot(1, 3, 2)
# # # plt.imshow(heatmap)
# # # plt.title("Grad-CAM Heatmap")
# # # plt.axis('off')

# # # plt.subplot(1, 3, 3)
# # # plt.imshow(superimposed_img)
# # # plt.title("Superimposed Image")
# # # plt.axis('off')

# # # plt.tight_layout()
# # # plt.show()





# # import tensorflow as tf
# # from tensorflow.keras.models import Model
# # from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# # from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# # import numpy as np
# # import matplotlib.pyplot as plt
# # import cv2
# # import os
# # from sklearn.model_selection import train_test_split

# # # --- Configuration ---
# # IMG_SIZE = (128, 128)
# # BATCH_SIZE = 32
# # EPOCHS = 50 
# # DATASET_PATH = 'Dataset_BUSI_with_GT'

# # # --- 1. Data Preparation (New Approach with Masks) ---

# # def load_and_preprocess_data_with_masks(dataset_path):
# #     """
# #     Loads images and masks, pairs them, and preprocesses them by cropping
# #     the image to the region of interest defined by the mask.
# #     """
# #     print("--- Loading and Preprocessing Data with Masks ---")
# #     images = []
# #     labels = []
# #     class_map = {'benign': 0, 'malignant': 1, 'normal': 2}
    
# #     for class_name in os.listdir(dataset_path):
# #         class_dir = os.path.join(dataset_path, class_name)
# #         if not os.path.isdir(class_dir):
# #             continue
            
# #         print(f"Processing class: {class_name}")
        
# #         # Get all non-mask images
# #         image_files = [f for f in os.listdir(class_dir) if '_mask' not in f and f.endswith('.png')]
        
# #         for image_name in image_files:
# #             # Construct paths for image and its corresponding mask
# #             base_name = image_name.split('.')[0]
# #             mask_name = f"{base_name}_mask.png"
            
# #             image_path = os.path.join(class_dir, image_name)
# #             mask_path = os.path.join(class_dir, mask_name)

# #             if not os.path.exists(mask_path):
# #                 continue

# #             # Load the original image and the mask
# #             image = cv2.imread(image_path)
# #             mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

# #             # For 'normal' images, there might not be a distinct mask.
# #             # In that case, we use the whole image.
# #             if class_name == 'normal' or cv2.countNonZero(mask) == 0:
# #                 cropped_image = cv2.resize(image, IMG_SIZE)
# #             else:
# #                 # Find the bounding box of the mask
# #                 contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# #                 if contours:
# #                     x, y, w, h = cv2.boundingRect(contours[0])
# #                     # Crop the original image using the bounding box
# #                     cropped_image = image[y:y+h, x:x+w]
# #                     cropped_image = cv2.resize(cropped_image, IMG_SIZE)
# #                 else: # Fallback if no contours found
# #                     cropped_image = cv2.resize(image, IMG_SIZE)

# #             images.append(cropped_image)
# #             labels.append(class_map[class_name])

# #     # Convert to numpy arrays and normalize
# #     images = np.array(images, dtype="float32") / 255.0
# #     labels = tf.keras.utils.to_categorical(np.array(labels), num_classes=len(class_map))
    
# #     print("\nData loading complete.")
# #     print(f"Loaded {len(images)} images.")
    
# #     return images, labels, {v: k for k, v in class_map.items()} # Return inverse map for labels

# # # Load the data
# # try:
# #     images, labels, class_names_map = load_and_preprocess_data_with_masks(DATASET_PATH)
# #     # Split data into training and validation sets
# #     X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=np.argmax(labels, axis=1))
# #     print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
# # except Exception as e:
# #     print(f"\nError during data loading: {e}")
# #     print("Please ensure the dataset directory is set up correctly.")
# #     exit()

# # # Create a tf.data pipeline for efficient training
# # train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=1024).batch(BATCH_SIZE)
# # val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE)


# # # --- 2. Model Building ---
# # def build_model(input_shape, num_classes):
# #     """Builds a deeper CNN for classification to improve accuracy."""
# #     inputs = Input(shape=input_shape)
    
# #     # Convolutional blocks
# #     x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
# #     x = MaxPooling2D((2, 2))(x)
    
# #     x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
# #     x = MaxPooling2D((2, 2))(x)
    
# #     x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
# #     x = MaxPooling2D((2, 2))(x)
    
# #     # Added a new convolutional block to make the model deeper
# #     x = Conv2D(256, (3, 3), activation='relu', padding='same', name='last_conv_layer')(x)
# #     x = MaxPooling2D((2, 2))(x)
    
# #     # Fully connected layers
# #     x = Flatten()(x)
# #     x = Dense(256, activation='relu')(x)
# #     x = Dropout(0.5)(x)
# #     outputs = Dense(num_classes, activation='softmax')(x)
    
# #     model = Model(inputs, outputs)
    
# #     optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
# #     model.compile(optimizer=optimizer,
# #                   loss='categorical_crossentropy',
# #                   metrics=['accuracy'])
# #     return model

# # # Get model input shape and number of classes
# # input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
# # num_classes = len(class_names_map)

# # model = build_model(input_shape, num_classes)
# # model.summary()


# # # --- 3. Model Training ---
# # print("\n--- Starting Model Training ---")

# # # Add callbacks for smarter training
# # early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# # reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)

# # history = model.fit(
# #     train_dataset,
# #     validation_data=val_dataset,
# #     epochs=EPOCHS,
# #     callbacks=[early_stopping, reduce_lr]
# # )
# # print("--- Model Training Finished ---")

# # # --- 4. Grad-CAM Implementation ---

# # def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
# #     """Generates a Grad-CAM heatmap."""
# #     grad_model = Model(
# #         model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
# #     )
# #     with tf.GradientTape() as tape:
# #         last_conv_layer_output, preds = grad_model(img_array)
# #         if pred_index is None:
# #             pred_index = tf.argmax(preds[0])
# #         class_channel = preds[:, pred_index]
# #     grads = tape.gradient(class_channel, last_conv_layer_output)
# #     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
# #     last_conv_layer_output = last_conv_layer_output[0]
# #     heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
# #     heatmap = tf.squeeze(heatmap)
# #     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
# #     return heatmap.numpy()

# # def superimpose_gradcam(img, heatmap, alpha=0.4):
# #     """Superimposes the heatmap on the original image."""
# #     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
# #     heatmap = np.uint8(255 * heatmap)
# #     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
# #     img = np.uint8(255 * img)
# #     superimposed_img = heatmap * alpha + img
# #     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
# #     return superimposed_img

# # # --- 5. Visualization ---
# # print("\n--- Generating Grad-CAM Visualization ---")

# # # Get a single image from the validation set for visualization
# # sample_image = X_val[0]
# # sample_label = y_val[0]
# # true_label_index = np.argmax(sample_label)
# # true_label_name = class_names_map[true_label_index]


# # # Preprocess image for the model
# # img_array = np.expand_dims(sample_image, axis=0)

# # # Make a prediction
# # preds = model.predict(img_array)
# # predicted_class_index = np.argmax(preds[0])
# # predicted_class_name = class_names_map[predicted_class_index]


# # print(f"True Label: {true_label_name}")
# # print(f"Predicted Label: {predicted_class_name} with confidence {preds[0][predicted_class_index]:.2f}")


# # # Generate heatmap
# # last_conv_layer_name = "last_conv_layer"
# # heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# # # Superimpose heatmap on image
# # superimposed_img = superimpose_gradcam(sample_image, heatmap)


# # # Display the results
# # plt.figure(figsize=(12, 5))

# # plt.subplot(1, 3, 1)
# # plt.imshow(cv2.cvtColor((sample_image * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
# # plt.title(f"Cropped Image\nTrue: {true_label_name}\nPred: {predicted_class_name}")
# # plt.axis('off')

# # plt.subplot(1, 3, 2)
# # plt.imshow(heatmap)
# # plt.title("Grad-CAM Heatmap")
# # plt.axis('off')

# # plt.subplot(1, 3, 3)
# # plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
# # plt.title("Superimposed Image")
# # plt.axis('off')

# # plt.tight_layout()
# # plt.show()





# import tensorflow as tf
# from tensorflow.keras.models import Model
# from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
# import os
# from sklearn.model_selection import train_test_split

# # --- Configuration ---
# IMG_SIZE = (128, 128)
# BATCH_SIZE = 32
# EPOCHS = 50 
# DATASET_PATH = 'Dataset_BUSI_with_GT'

# # --- 1. Data Preparation (New Approach with Masks) ---

# def load_and_preprocess_data_with_masks(dataset_path):
#     """
#     Loads images and masks, pairs them, and preprocesses them by cropping
#     the image to the region of interest defined by the mask.
#     """
#     print("--- Loading and Preprocessing Data with Masks ---")
#     images = []
#     labels = []
#     class_map = {'benign': 0, 'malignant': 1, 'normal': 2}
    
#     for class_name in os.listdir(dataset_path):
#         class_dir = os.path.join(dataset_path, class_name)
#         if not os.path.isdir(class_dir):
#             continue
            
#         print(f"Processing class: {class_name}")
        
#         # Get all non-mask images
#         image_files = [f for f in os.listdir(class_dir) if '_mask' not in f and f.endswith('.png')]
        
#         for image_name in image_files:
#             # Construct paths for image and its corresponding mask
#             base_name = image_name.split('.')[0]
#             mask_name = f"{base_name}_mask.png"
            
#             image_path = os.path.join(class_dir, image_name)
#             mask_path = os.path.join(class_dir, mask_name)

#             if not os.path.exists(mask_path):
#                 continue

#             # Load the original image and the mask
#             image = cv2.imread(image_path)
#             mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

#             # For 'normal' images, there might not be a distinct mask.
#             # In that case, we use the whole image.
#             if class_name == 'normal' or cv2.countNonZero(mask) == 0:
#                 cropped_image = cv2.resize(image, IMG_SIZE)
#             else:
#                 # Find the bounding box of the mask
#                 contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#                 if contours:
#                     x, y, w, h = cv2.boundingRect(contours[0])
#                     # Crop the original image using the bounding box
#                     cropped_image = image[y:y+h, x:x+w]
#                     cropped_image = cv2.resize(cropped_image, IMG_SIZE)
#                 else: # Fallback if no contours found
#                     cropped_image = cv2.resize(image, IMG_SIZE)

#             images.append(cropped_image)
#             labels.append(class_map[class_name])

#     # Convert to numpy arrays and normalize
#     images = np.array(images, dtype="float32") / 255.0
#     labels = tf.keras.utils.to_categorical(np.array(labels), num_classes=len(class_map))
    
#     print("\nData loading complete.")
#     print(f"Loaded {len(images)} images.")
    
#     return images, labels, {v: k for k, v in class_map.items()} # Return inverse map for labels

# # Load the data
# try:
#     images, labels, class_names_map = load_and_preprocess_data_with_masks(DATASET_PATH)
#     # Split data into training and validation sets
#     X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=np.argmax(labels, axis=1))
#     print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
# except Exception as e:
#     print(f"\nError during data loading: {e}")
#     print("Please ensure the dataset directory is set up correctly.")
#     exit()

# # Create a tf.data pipeline for efficient training
# train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=1024).batch(BATCH_SIZE)
# val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE)


# # --- 2. Model Building ---
# def build_model(input_shape, num_classes):
#     """Builds a deeper CNN for classification to improve accuracy."""
#     inputs = Input(shape=input_shape)
    
#     # Convolutional blocks
#     x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
#     x = MaxPooling2D((2, 2))(x)
    
#     x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
#     x = MaxPooling2D((2, 2))(x)
    
#     x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
#     x = MaxPooling2D((2, 2))(x)
    
#     # Added a new convolutional block to make the model deeper
#     x = Conv2D(256, (3, 3), activation='relu', padding='same', name='last_conv_layer')(x)
#     x = MaxPooling2D((2, 2))(x)
    
#     # Fully connected layers
#     x = Flatten()(x)
#     x = Dense(256, activation='relu')(x)
#     x = Dropout(0.5)(x)
#     outputs = Dense(num_classes, activation='softmax')(x)
    
#     model = Model(inputs, outputs)
    
#     optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
#     model.compile(optimizer=optimizer,
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'])
#     return model

# # Get model input shape and number of classes
# input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
# num_classes = len(class_names_map)

# model = build_model(input_shape, num_classes)
# model.summary()


# # --- 3. Model Training ---
# print("\n--- Starting Model Training ---")

# # Add callbacks for smarter training
# early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)

# history = model.fit(
#     train_dataset,
#     validation_data=val_dataset,
#     epochs=EPOCHS,
#     callbacks=[early_stopping, reduce_lr]
# )
# print("--- Model Training Finished ---")


# # --- 4. Save Model and History for Analysis ---
# print("\n--- Saving model and training history ---")
# model.save('breast_cancer_model.keras')
# np.save('model_history.npy', history.history)
# print("Model and history saved successfully.")


# # --- 5. Grad-CAM Implementation ---

# def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
#     """Generates a Grad-CAM heatmap."""
#     grad_model = Model(
#         model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
#     )
#     with tf.GradientTape() as tape:
#         last_conv_layer_output, preds = grad_model(img_array)
#         if pred_index is None:
#             pred_index = tf.argmax(preds[0])
#         class_channel = preds[:, pred_index]
#     grads = tape.gradient(class_channel, last_conv_layer_output)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     last_conv_layer_output = last_conv_layer_output[0]
#     heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)
#     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
#     return heatmap.numpy()

# def superimpose_gradcam(img, heatmap, alpha=0.4):
#     """Superimposes the heatmap on the original image."""
#     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
#     heatmap = np.uint8(255 * heatmap)
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     img = np.uint8(255 * img)
#     superimposed_img = heatmap * alpha + img
#     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
#     return superimposed_img

# # --- 6. Visualization ---
# print("\n--- Generating Grad-CAM Visualization ---")

# # Get a single image from the validation set for visualization
# sample_image = X_val[0]
# sample_label = y_val[0]
# true_label_index = np.argmax(sample_label)
# true_label_name = class_names_map[true_label_index]


# # Preprocess image for the model
# img_array = np.expand_dims(sample_image, axis=0)

# # Make a prediction
# preds = model.predict(img_array)
# predicted_class_index = np.argmax(preds[0])
# predicted_class_name = class_names_map[predicted_class_index]


# print(f"True Label: {true_label_name}")
# print(f"Predicted Label: {predicted_class_name} with confidence {preds[0][predicted_class_index]:.2f}")


# # Generate heatmap
# last_conv_layer_name = "last_conv_layer"
# heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# # Superimpose heatmap on image
# superimposed_img = superimpose_gradcam(sample_image, heatmap)


# # Display the results
# plt.figure(figsize=(12, 5))

# plt.subplot(1, 3, 1)
# plt.imshow(cv2.cvtColor((sample_image * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
# plt.title(f"Cropped Image\nTrue: {true_label_name}\nPred: {predicted_class_name}")
# plt.axis('off')

# plt.subplot(1, 3, 2)
# plt.imshow(heatmap)
# plt.title("Grad-CAM Heatmap")
# plt.axis('off')

# plt.subplot(1, 3, 3)
# plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
# plt.title("Superimposed Image")
# plt.axis('off')

# plt.tight_layout()
# plt.show()





import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from sklearn.model_selection import train_test_split

# --- Configuration ---
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50 
DATASET_PATH = 'Dataset_BUSI_with_GT'

# --- 1. Data Preparation (New Approach with Masks) ---

def load_and_preprocess_data_with_masks(dataset_path):
    """
    Loads images and masks, pairs them, and preprocesses them by cropping
    the image to the region of interest defined by the mask.
    """
    print("--- Loading and Preprocessing Data with Masks ---")
    images = []
    labels = []
    class_map = {'benign': 0, 'malignant': 1, 'normal': 2}
    
    for class_name in os.listdir(dataset_path):
        class_dir = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"Processing class: {class_name}")
        
        # Get all non-mask images
        image_files = [f for f in os.listdir(class_dir) if '_mask' not in f and f.endswith('.png')]
        
        for image_name in image_files:
            # Construct paths for image and its corresponding mask
            base_name = image_name.split('.')[0]
            mask_name = f"{base_name}_mask.png"
            
            image_path = os.path.join(class_dir, image_name)
            mask_path = os.path.join(class_dir, mask_name)

            if not os.path.exists(mask_path):
                continue

            # Load the original image and the mask
            image = cv2.imread(image_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # For 'normal' images, there might not be a distinct mask.
            # In that case, we use the whole image.
            if class_name == 'normal' or cv2.countNonZero(mask) == 0:
                cropped_image = cv2.resize(image, IMG_SIZE)
            else:
                # Find the bounding box of the mask
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    x, y, w, h = cv2.boundingRect(contours[0])
                    # Crop the original image using the bounding box
                    cropped_image = image[y:y+h, x:x+w]
                    cropped_image = cv2.resize(cropped_image, IMG_SIZE)
                else: # Fallback if no contours found
                    cropped_image = cv2.resize(image, IMG_SIZE)

            images.append(cropped_image)
            labels.append(class_map[class_name])

    # Convert to numpy arrays and normalize
    images = np.array(images, dtype="float32") / 255.0
    labels = tf.keras.utils.to_categorical(np.array(labels), num_classes=len(class_map))
    
    print("\nData loading complete.")
    print(f"Loaded {len(images)} images.")
    
    return images, labels, {v: k for k, v in class_map.items()} # Return inverse map for labels

# Load the data
try:
    images, labels, class_names_map = load_and_preprocess_data_with_masks(DATASET_PATH)
    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=np.argmax(labels, axis=1))
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
except Exception as e:
    print(f"\nError during data loading: {e}")
    print("Please ensure the dataset directory is set up correctly.")
    exit()

# Create a tf.data pipeline for efficient training
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=1024).batch(BATCH_SIZE)
val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE)


# --- 2. Model Building ---
def build_model(input_shape, num_classes):
    """Builds a deeper CNN for classification to improve accuracy."""
    inputs = Input(shape=input_shape)
    
    # Convolutional blocks
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D((2, 2))(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    
    # Added a new convolutional block to make the model deeper
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='last_conv_layer')(x)
    x = MaxPooling2D((2, 2))(x)
    
    # Fully connected layers
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# Get model input shape and number of classes
input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
num_classes = len(class_names_map)

model = build_model(input_shape, num_classes)
model.summary()


# --- 3. Model Training ---
print("\n--- Starting Model Training ---")

# Add callbacks for smarter training
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=[early_stopping, reduce_lr]
)
print("--- Model Training Finished ---")


# --- 4. Save Model and History for Analysis ---
print("\n--- Saving model and training history ---")
model.save('breast_cancer_model.keras')
np.save('model_history.npy', history.history)
print("Model and history saved successfully.")


# --- 5. Grad-CAM Implementation ---
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generates a Grad-CAM heatmap."""
    grad_model = Model(
        model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def superimpose_gradcam(img, heatmap, alpha=0.4):
    """Superimposes the heatmap on the original image."""
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    img = np.uint8(255 * img)
    superimposed_img = heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    return superimposed_img

# --- 6. Visualization ---
print("\n--- Generating Grad-CAM Visualization ---")

# Get a single image from the validation set for visualization
sample_image = X_val[0]
sample_label = y_val[0]
true_label_index = np.argmax(sample_label)
true_label_name = class_names_map[true_label_index]


# Preprocess image for the model
img_array = np.expand_dims(sample_image, axis=0)

# Make a prediction
preds = model.predict(img_array)
predicted_class_index = np.argmax(preds[0])
predicted_class_name = class_names_map[predicted_class_index]


print(f"True Label: {true_label_name}")
print(f"Predicted Label: {predicted_class_name} with confidence {preds[0][predicted_class_index]:.2f}")


# Generate heatmap
last_conv_layer_name = "last_conv_layer"
heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# Superimpose heatmap on image
superimposed_img = superimpose_gradcam(sample_image, heatmap)


# Display the results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor((sample_image * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
plt.title(f"Cropped Image\nTrue: {true_label_name}\nPred: {predicted_class_name}")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(heatmap)
plt.title("Grad-CAM Heatmap")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
plt.title("Superimposed Image")
plt.axis('off')

plt.tight_layout()
plt.show()

