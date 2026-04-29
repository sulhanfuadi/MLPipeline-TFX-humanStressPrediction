
import keras_tuner as kt
import tensorflow as tf
import tensorflow_transform as tft
from tensorflow.keras import layers
from typing import NamedTuple, Dict, Text, Any
from tfx.components.trainer.fn_args_utils import FnArgs
from keras_tuner.engine.base_tuner import BaseTuner

def transformed_name(key):
    return f"{key}_xf"

def gzip_reader_fn(filenames):
    return tf.data.TFRecordDataset(filenames, compression_type="GZIP")

def input_fn(file_pattern, tf_transform_output, batch_size=32):
    transform_feature_spec = tf_transform_output.transformed_feature_spec().copy()
    dataset = tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=transform_feature_spec,
        reader=gzip_reader_fn,
        label_key=transformed_name("label"),
    )
    return dataset

def model_builder(hp):
    inputs = tf.keras.Input(shape=(1,), name=transformed_name("text"), dtype=tf.string)
    x = layers.TextVectorization(
        max_tokens=1000,
        output_mode="int",
        output_sequence_length=50
    )(inputs)
    x = layers.Embedding(input_dim=1000, output_dim=8)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(hp.Int("units", min_value=16, max_value=32, step=16), activation="relu")(x)
    x = layers.Dropout(0.2)(x)  # Fixed dropout rate
    outputs = layers.Dense(3, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# Define TunerFnResult as a NamedTuple
TunerFnResult = NamedTuple(
    "TunerFnResult",
    [("tuner", BaseTuner), ("fit_kwargs", Dict[Text, Any])],
)

def tuner_fn(fn_args: FnArgs) -> TunerFnResult:
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)
    train_dataset = input_fn(fn_args.train_files, tf_transform_output)
    eval_dataset = input_fn(fn_args.eval_files, tf_transform_output)

    tuner = kt.RandomSearch(
        hypermodel=model_builder,
        objective="val_accuracy",
        max_trials=3,
        executions_per_trial=1,
        directory=fn_args.working_dir,
        project_name="human_stress_tuning",
    )

    return TunerFnResult(
        tuner=tuner,
        fit_kwargs={
            "x": train_dataset,
            "validation_data": eval_dataset,
            "epochs": 2,
        },
    )
