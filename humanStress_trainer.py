
# Import required libraries for TensorFlow, TensorFlow Transform, Keras, and TFX utilities
import tensorflow as tf
import tensorflow_transform as tft
from tensorflow.keras import layers
import os
# import tensorflow_hub as hub
from tfx.components.trainer.fn_args_utils import FnArgs

# Define constants for label and feature keys
LABEL_KEY = "label"
FEATURE_KEY = "text"

# Rename transformed features to append '_xf' to the original feature names
def transformed_name(key):
    return key + "_xf"

# Function to read compressed TFRecord files
def gzip_reader_fn(filenames):
    return tf.data.TFRecordDataset(filenames, compression_type='GZIP')

# Create a batched dataset from transformed features
def input_fn(file_pattern, tf_transform_output, num_epochs, batch_size=64) -> tf.data.Dataset:
    # Load transformed feature specification from TensorFlow Transform
    transform_feature_spec = tf_transform_output.transformed_feature_spec().copy()

    # Create a batched dataset with specified features, labels, and batch size
    dataset = tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=transform_feature_spec,
        reader=gzip_reader_fn,
        num_epochs=num_epochs,
        label_key=transformed_name(LABEL_KEY)
    )
    return dataset

# Define hyperparameters for text tokenization and sequence processing
VOCAB_SIZE = 10000
SEQUENCE_LENGTH = 100

# Create a TextVectorization layer to tokenize and standardize text inputs
vectorize_layer = layers.TextVectorization(
    standardize="lower_and_strip_punctuation",
    max_tokens=VOCAB_SIZE,
    output_mode='int',
    output_sequence_length=SEQUENCE_LENGTH
)

# Define embedding dimensions for word embeddings
embedding_dim = 16

# Build the deep learning model for text classification
def model_builder():
    # Define input layer for raw text (transformed feature)
    inputs = tf.keras.Input(shape=(1,), name=transformed_name(FEATURE_KEY), dtype=tf.string)

    # # Reshape the input to match the expected format for processing
    # reshaped_narrative = tf.reshape(inputs, [-1])

    # Reshape the input to match the expected format for processing using layers.Reshape
    reshaped_narrative = layers.Reshape((-1,))(inputs)  # Use layers.Reshape

    # Apply vectorization and embedding layers
    x = vectorize_layer(reshaped_narrative)
    x = layers.Embedding(VOCAB_SIZE, embedding_dim, name="embedding")(x)
    x = layers.GlobalAveragePooling1D()(x)

    # Add fully connected (dense) layers
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)

    # Output layer with sigmoid activation for binary classification
    outputs = layers.Dense(1, activation="sigmoid")(x)

    # Compile the model with binary cross-entropy loss and Adam optimizer
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(0.01),
        metrics=[tf.keras.metrics.BinaryAccuracy()]
    )

    # Print model summary
    model.summary()
    return model

# Create a function to preprocess raw request data for deployment
def _get_serve_tf_examples_fn(model, tf_transform_output):
    # Attach TFT transform features layer to the model
    model.tft_layer = tf_transform_output.transform_features_layer()

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples):
        # Parse raw features and apply transformations
        feature_spec = tf_transform_output.raw_feature_spec()
        feature_spec.pop(LABEL_KEY)  # Remove label key from feature spec
        parsed_features = tf.io.parse_example(serialized_tf_examples, feature_spec)
        transformed_features = model.tft_layer(parsed_features)
        return model(transformed_features)

    return serve_tf_examples_fn

# Define a function to get the filepath with .keras extension
def get_keras_filepath(model_dir):
  return os.path.join(model_dir, 'model.keras')

# Define the main function to execute training and save the model
def run_fn(fn_args: FnArgs) -> None:
    # Specify directory for TensorBoard logs
    log_dir = os.path.join(os.path.dirname(fn_args.serving_model_dir), 'logs')

    # # Configure TensorBoard callback
    # tensorboard_callback = tf.keras.callbacks.TensorBoard(
    #     log_dir=log_dir, update_freq='batch'
    # )

    # Configure TensorBoard callback using tf.keras.callbacks.TensorBoard
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir, update_freq='batch', profile_batch=0  # Add profile_batch=0
    )

    # # Configure TensorBoard callback using tf.summary writer
    # writer = tf.summary.create_file_writer(log_dir)  # Create summary writer

    # def write_summary(epoch, logs):
    #     with writer.as_default():
    #         for name, value in logs.items():
    #             tf.summary.scalar(name, value, step=epoch)  # Log scalars
    #         writer.flush()

    # tensorboard_callback = tf.keras.callbacks.LambdaCallback(
    #     on_epoch_end=write_summary  # Use lambda callback
    # )

    # Early stopping callback to prevent overfitting
    es = tf.keras.callbacks.EarlyStopping(
        monitor='val_binary_accuracy', mode='max', verbose=1, patience=10
    )

    # Get filepath with .keras extension
    filepath = get_keras_filepath(fn_args.serving_model_dir)

    # Model checkpoint callback to save the best model
    mc = tf.keras.callbacks.ModelCheckpoint(
        filepath, monitor='val_binary_accuracy',
        mode='max', verbose=1, save_best_only=True
    )

    # # Model checkpoint callback to save the best model
    # mc = tf.keras.callbacks.ModelCheckpoint(
    #     fn_args.serving_model_dir, monitor='val_binary_accuracy',
    #     mode='max', verbose=1, save_best_only=True
    # )

    # Load the transform graph output for data transformation
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)

    # Create training and validation datasets
    train_set = input_fn(fn_args.train_files, tf_transform_output, num_epochs=10)
    val_set = input_fn(fn_args.eval_files, tf_transform_output, num_epochs=10)

    # Adapt the TextVectorization layer based on the training dataset
    vectorize_layer.adapt(
        [j[0].numpy()[0] for j in [
            i[0][transformed_name(FEATURE_KEY)]
            for i in list(train_set)]
        ]
    )

    # Build the model
    model = model_builder()

    # Train the model with training and validation datasets
    model.fit(
        x=train_set,
        validation_data=val_set,
        callbacks=[tensorboard_callback, es, mc],
        steps_per_epoch=1000,
        validation_steps=1000,
        epochs=10
    )

    # Define model signatures for serving
    signatures = {
        'serving_default': _get_serve_tf_examples_fn(model, tf_transform_output).get_concrete_function(
            tf.TensorSpec(
                shape=[None], dtype=tf.string, name='examples'
            )
        )
    }

    # # Save the trained model for serving
    # model.save(fn_args.serving_model_dir, save_format='tf', signatures=signatures)

    # # Save the trained model for serving
    # model.save(fn_args.serving_model_dir, signatures=signatures) # remove save_format argument

    # Use tf.saved_model.save instead for SavedModel in Keras 3
    tf.saved_model.save(model, fn_args.serving_model_dir, signatures=signatures)
