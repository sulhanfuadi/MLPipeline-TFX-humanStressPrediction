# Machine Learning Pipeline - Human Stress Prediction

## Dataset

The dataset used in this project is the [Human Stress Prediction](https://www.kaggle.com/datasets/kreeshrajani/human-stress-prediction) dataset. It contains various features, but this project focuses on two key attributes:

- **Text**: Descriptive textual inputs, such as social media posts or written entries.
- **Label**: Binary labels indicating whether the text reflects stress or not.

## Problem

Stress is a common yet significant issue affecting both mental and physical health. Excessive stress leads to decreased productivity, poor decision-making, and long-term health complications. Traditional stress detection methods are often intrusive, time-consuming, or inaccessible to many individuals. The need for an efficient, non-intrusive, and scalable solution to detect stress levels early is critical to supporting mental health initiatives and providing timely interventions.

## Machine Learning Solution

This project aims to create a machine learning model capable of analyzing text to identify stress levels. By extracting linguistic patterns from textual inputs, the model provides a scalable and efficient solution for stress detection. Such a solution can help individuals and organizations detect stress early, enabling appropriate interventions and mental health support.

## Data Processing Method

The following methods are used to process the dataset:

1. **Text Cleaning**: Text is converted to lowercase, special characters are removed, and the text is tokenized.
2. **Label Encoding**: Labels are converted to binary integer values (0 for no stress, 1 for stress).
3. **Feature Selection**: Only relevant features (`text` and `label`) are retained for training and evaluation.
4. **Data Splitting**: The dataset is split into training (80%) and evaluation (20%) subsets to ensure proper model validation.

## Model Architecture

The model is designed using a deep learning architecture optimized for text classification. Key components include:

1. **Text Vectorization Layer**: Converts raw text into tokenized sequences for processing.
2. **Embedding Layer**: Projects tokenized sequences into dense vector spaces with an embedding dimension of 16.
3. **GlobalAveragePooling1D Layer**: Aggregates sequence dimensions into a single vector by averaging embeddings.
4. **Dense Layers**: Two fully connected layers with 64 and 32 neurons, respectively, using ReLU activation.
5. **Output Layer**: A single neuron with sigmoid activation to classify binary labels (stress or no stress).

The model is trained using the following configurations:

- **Loss Function**: `binary_crossentropy` to optimize binary classification performance.
- **Optimizer**: Adam, which ensures efficient convergence.
- **Batch Size**: 32.
- **Epochs**: 20.

## Evaluation Metrics

The model's performance is evaluated using the following metrics:

1. **AUC (Area Under the Curve)**: Measures the ability of the model to distinguish between stressed and non-stressed instances.
2. **Binary Accuracy**: Assesses the proportion of correctly predicted labels.
3. **Confusion Matrix Metrics**:
   - **True Positives (TP)**: Correctly classified stressed instances.
   - **True Negatives (TN)**: Correctly classified non-stressed instances.
   - **False Positives (FP)**: Non-stressed instances incorrectly classified as stressed.
   - **False Negatives (FN)**: Stressed instances incorrectly classified as non-stressed.

## Model Performance

The model achieved the following results during evaluation:

- **AUC**: 0.7738, indicating moderate capability in distinguishing stress levels.
- **Binary Accuracy**: 70.78%, demonstrating reasonable classification accuracy.
- **Confusion Matrix**:
  - **True Positives**: 198
  - **True Negatives**: 209
  - **False Positives**: 67
  - **False Negatives**: 101

### Performance Summary

While the model demonstrates good baseline performance, there is significant room for improvement. Reducing false negatives is particularly important to minimize missed stress detections, ensuring more reliable predictions. Future work will explore advanced architectures and additional feature engineering to enhance these results.
