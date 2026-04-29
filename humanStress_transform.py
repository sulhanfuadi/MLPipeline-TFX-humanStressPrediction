
import tensorflow as tf

LABEL_KEY = "label"  # Key for the label column in the dataset.
FEATURE_KEY = "text"  # Key for the text feature column in the dataset.

def transformed_name(key):
    """Appends '_xf' to the feature or label name to indicate transformation."""
    return key + "_xf"

def preprocessing_fn(inputs):
    """Defines the preprocessing steps for the dataset."""
    outputs = {}
    # Map labels
    outputs[transformed_name(LABEL_KEY)] = tf.cast(inputs[LABEL_KEY], tf.int64)
    # Convert sentences to lowercase for normalization.
    outputs[transformed_name(FEATURE_KEY)] = tf.strings.lower(inputs[FEATURE_KEY])
    return outputs
