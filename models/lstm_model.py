import numpy as np
from typing import Tuple, Optional, List
from config.settings import (
    MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, HIDDEN_UNITS,
    DROPOUT_RATE, LEARNING_RATE, BATCH_SIZE, EPOCHS,
    EMOTION_CLASSES
)

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import (
        Input, Embedding, LSTM, Dense, Dropout,
        Layer, GlobalAveragePooling1D, Concatenate
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Some functionality will be limited.")


class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="attention_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, **kwargs):
        e = tf.keras.backend.tanh(
            tf.keras.backend.dot(inputs, self.W) + self.b
        )
        e = tf.keras.backend.squeeze(e, axis=-1)
        alpha = tf.keras.backend.softmax(e)
        alpha = tf.keras.backend.expand_dims(alpha, axis=-1)
        output = inputs * alpha
        return tf.keras.backend.sum(output, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        return config


class LSTMSentimentModel:
    def __init__(self, vocab_size: int, max_sequence_length: int = None):
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length or MAX_SEQUENCE_LENGTH
        self.model = None
        self.history = None
        
        if TF_AVAILABLE:
            self._build_model()

    def _build_model(self):
        inputs = Input(shape=(self.max_sequence_length,))
        
        embedding = Embedding(
            input_dim=self.vocab_size,
            output_dim=EMBEDDING_DIM,
            input_length=self.max_sequence_length,
            mask_zero=True
        )(inputs)
        
        lstm_forward = LSTM(
            units=HIDDEN_UNITS,
            return_sequences=True,
            dropout=DROPOUT_RATE,
            recurrent_dropout=DROPOUT_RATE
        )(embedding)
        
        lstm_backward = LSTM(
            units=HIDDEN_UNITS,
            return_sequences=True,
            go_backwards=True,
            dropout=DROPOUT_RATE,
            recurrent_dropout=DROPOUT_RATE
        )(embedding)
        
        lstm_concat = Concatenate(axis=-1)([lstm_forward, lstm_backward])
        
        attention = AttentionLayer()(lstm_concat)
        
        avg_pool = GlobalAveragePooling1D()(lstm_concat)
        
        combined = Concatenate(axis=-1)([attention, avg_pool])
        
        dense1 = Dense(HIDDEN_UNITS, activation="relu")(combined)
        dropout1 = Dropout(DROPOUT_RATE)(dense1)
        
        dense2 = Dense(HIDDEN_UNITS // 2, activation="relu")(dropout1)
        dropout2 = Dropout(DROPOUT_RATE)(dense2)
        
        outputs = Dense(len(EMOTION_CLASSES), activation="softmax")(dropout2)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = None,
              batch_size: int = None) -> dict:
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for training")
        
        epochs = epochs or EPOCHS
        batch_size = batch_size or BATCH_SIZE
        
        y_train_categorical = to_categorical(
            y_train, num_classes=len(EMOTION_CLASSES)
        )
        
        validation_data = None
        if X_val is not None and y_val is not None:
            y_val_categorical = to_categorical(
                y_val, num_classes=len(EMOTION_CLASSES)
            )
            validation_data = (X_val, y_val_categorical)
        
        self.history = self.model.fit(
            X_train, y_train_categorical,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=1
        )
        
        return self.history.history

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, List[str], np.ndarray]:
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for prediction")
        
        predictions = self.model.predict(X, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        predicted_labels = [EMOTION_CLASSES[i] for i in predicted_classes]
        
        return predictions, predicted_labels, predicted_classes

    def predict_single(self, X: np.ndarray) -> dict:
        if len(X.shape) == 1:
            X = np.expand_dims(X, axis=0)
        
        predictions, labels, classes = self.predict(X)
        
        return {
            "emotion_class": labels[0],
            "emotion_index": int(classes[0]),
            "confidence": float(predictions[0][classes[0]]),
            "probabilities": {
                EMOTION_CLASSES[i]: float(predictions[0][i])
                for i in range(len(EMOTION_CLASSES))
            }
        }

    def save(self, filepath: str):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for saving models")
        self.model.save(filepath)

    def load(self, filepath: str):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for loading models")
        custom_objects = {"AttentionLayer": AttentionLayer}
        self.model = load_model(filepath, custom_objects=custom_objects)

    def summary(self):
        if self.model:
            self.model.summary()
