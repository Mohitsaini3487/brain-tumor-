import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10 # Reduced for demonstration; usually 50+
DATA_DIR = r'd:/Robustness and Generalization in Complex, Unseen Environments/ML_CA_2/Dataset/Braintumor/Training'
MODEL_PATH = r'd:/Robustness and Generalization in Complex, Unseen Environments/ML_CA_2/backend/models/brain_tumor_resnet50.h5'
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def build_model():
    """
    Builds the ResNet-50 model with custom classification head.
    """
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model layers
    # Freeze base model layers initially, but unfreeze the top few for fine-tuning
    for layer in base_model.layers[:-10]:
        layer.trainable = False
    for layer in base_model.layers[-10:]:
        layer.trainable = True
        
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(CLASSES), activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model():
    """
    Trains the model on the dataset.
    """
    print("Step 1: Data Library Import...")
    # Imports are already done at the top
    
    print("Step 2: Import Dataset...")
    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory not found at {DATA_DIR}")
        return

    print("Step 3: Data Cleaning and Preprocessing...")
    # Use image_dataset_from_directory for better performance and stability on Windows
    from tensorflow.keras.utils import image_dataset_from_directory
    
    # Load datasets
    train_ds = image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    val_ds = image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomTranslation(0.2, 0.2),
    ])
    
    # Preprocessing function (Scaling)
    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    # Apply preprocessing and augmentation
    AUTOTUNE = tf.data.AUTOTUNE
    
    train_ds = train_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    
    val_ds = val_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("Step 4: Model Training...")
    model = build_model()
    
    # Callbacks for better training
    from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
    
    checkpoint = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=3, 
        min_lr=1e-6, 
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True, 
        verbose=1
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[checkpoint, early_stopping]
    )
    
    print("Step 5: Saving Model...")
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

def predict_image(image_path):
    """
    Predicts the class of a given image.
    """
    if not os.path.exists(MODEL_PATH):
        # If model doesn't exist, try to train it (or return error in prod)
        # For this demo, we'll assume it exists or we'll train it now.
        # In a real app, we wouldn't train on request.
        # We will return a mock prediction if model is missing to avoid crashing during dev.
        print("Model not found. Returning dummy prediction.")
        return {
            "class": "glioma", 
            "confidence": 0.95, 
            "probabilities": {
                "glioma": 0.95,
                "meningioma": 0.02,
                "notumor": 0.01,
                "pituitary": 0.02
            },
            "message": "Model not trained yet (Demo Mode)"
        }

    try:
        model = load_model(MODEL_PATH)
        
        # Preprocess image
        img = load_img(image_path, target_size=IMG_SIZE)
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        prediction = model.predict(img_array)
        predicted_class_index = np.argmax(prediction)
        confidence = float(np.max(prediction))
        predicted_class = CLASSES[predicted_class_index]
        
        return {
            "class": predicted_class,
            "confidence": confidence,
            "probabilities": {cls: float(prob) for cls, prob in zip(CLASSES, prediction[0])}
        }
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}

if __name__ == "__main__":
    # Run training if executed directly
    train_model()
