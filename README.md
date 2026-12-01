# Plant Disease Classification

Computer vision course project for TECH 4982 using the PlantVillage
image dataset.

Student: Cielo Reque Y

Prof: Meng Xu

TECH 4982

## Project Overview

This project investigates multiclass plant disease classification using
images of healthy and diseased plant leaves. The goal is to classify each
input image into one of 38 PlantVillage categories.

Plant disease recognition is a relevant computer vision problem because
plant diseases can negatively affect crop health and agricultural
productivity. Image classification may support faster and more scalable
preliminary screening of visible plant symptoms.

This system is an academic computer vision project and should not be treated
as a replacement for professional agricultural diagnosis.

## Dataset

**Dataset:** PlantVillage

**Dataset source:**  
[View the PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/mohitsingh1804/plantvillage)

The selected dataset contains 54,305 RGB leaf images organized into 38
classes. Each image is stored in a folder whose name represents the plant
species and health condition or disease.

Examples of class labels include:

- `Apple___Apple_scab`
- `Corn_(maize)___Common_rust_`
- `Potato___healthy`
- `Tomato___Late_blight`
- `Tomato___healthy`

The folder names provide the target class annotations used for supervised
training and evaluation.

The PlantVillage images are not stored in this repository. The notebook
downloads the dataset from its public source.

## Dataset Split

The dataset was divided using stratified sampling so that all 38 classes
appeared in each subset.

| Subset | Number of Images | Percentage |
|:---|---:|---:|
| Training | 38,013 | 70% |
| Validation | 8,146 | 15% |
| Testing | 8,146 | 15% |
| Total | 54,305 | 100% |

The test subset remained separate from model training and was used for the
final evaluation.

## Class Imbalance

The PlantVillage class distribution is imbalanced. Some classes contain
substantially more images than others. Therefore, overall accuracy alone may
hide weak performance on classes with fewer images.

To address this issue, Method 1 uses balanced class weights calculated from
the training subset only. Smaller classes receive larger weights during
training, while larger classes receive smaller weights.

The validation and test subsets retain their original distributions. They
are not oversampled or artificially balanced.

The following imbalance-aware evaluation outputs are included:

- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Raw confusion matrix
- Normalized confusion matrix

## Methods

The complete project is designed to compare three different computer vision
methods:

1. Small CNN trained from scratch with class-weighted training
2. Histogram of Oriented Gradients features with an SVM classifier
3. ResNet-18 transfer learning

The current midterm implementation includes Method 1.

## Method 1: Class-Weighted Small CNN

Method 1 is a convolutional neural network trained from scratch. It serves
as the project's baseline deep-learning method and does not use pretrained
weights.

The architecture contains four convolutional blocks with:

- Convolutional layers
- ReLU activation
- Batch normalization
- Max pooling
- Global average pooling
- Dropout
- A 38-class softmax output
  
The training images are augmented using horizontal flipping, rotation, zoom,
and contrast changes.

## Implementation Details

| Setting | Value |
|:---|:---|
| Input image size | 128 × 128 RGB |
| Number of classes | 38 |
| Batch size | 64 |
| Maximum epochs | 10 |
| Epochs completed | 8 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Imbalance strategy | Balanced class weights |
| Class-weight source | Training subset only |
| Random seed | 42 |
| Training time | 9.76 minutes |

Early stopping was used to monitor validation loss and restore the best model
weights. A learning-rate reduction callback was also used.

## Evaluation Metrics

The model was evaluated using the following principal metrics:

- **Accuracy:** Proportion of test images assigned the correct class.
- **Macro precision:** Average class precision with equal weight given to
  each of the 38 classes.
- **Macro recall:** Average class recall with equal weight given to each
  class.
- **Macro F1-score:** Average class F1-score with equal weight given to each
  class.

Weighted precision, weighted recall, and weighted F1-score are also reported
as supplementary measurements.

## Midterm Results

| Method | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|:---|---:|---:|---:|---:|
| Small CNN with class-weighted training | 0.8858 | 0.8602 | 0.8980 | 0.8695 |

### Supplementary Metrics

| Weighted Precision | Weighted Recall | Weighted F1-score | Training Time |
|---:|---:|---:|---:|
| 0.9038 | 0.8858 | 0.8882 | 9.76 minutes |

The class-weighted CNN achieved a test accuracy of 0.8858 and a macro
F1-score of 0.8695. Macro recall was 0.8980, showing that the model identified
a high proportion of test images across the 38 classes when each class was
given equal importance.

The weighted F1-score of 0.8882 was higher than the macro F1-score of 0.8695.
This difference shows that performance was stronger when classes with more
test images contributed proportionally to the measurement. Therefore,
per-class results and macro metrics are included in addition to accuracy.

## Selected Per-Class Results

The following table presents selected classes with relatively strong and
weak F1-scores. The complete results for all 38 classes are available in
`results/method1_per_class_results.csv`.

| Class | Precision | Recall | F1-score | Test Images |
|:---|---:|---:|---:|---:|
| Corn (maize) - Common rust | 1.0000 | 0.9721 | 0.9858 | 179 |
| Corn (maize) - Healthy | 0.9940 | 0.9540 | 0.9736 | 174 |
| Squash - Powdery mildew | 0.9512 | 0.9927 | 0.9715 | 275 |
| Strawberry - Leaf scorch | 0.9645 | 0.9760 | 0.9702 | 167 |
| Orange - Huanglongbing | 0.9935 | 0.9322 | 0.9619 | 826 |
| Tomato - Target Spot | 0.7574 | 0.7251 | 0.7409 | 211 |
| Corn (maize) - Gray leaf spot | 0.5827 | 0.9610 | 0.7255 | 77 |
| Potato - Healthy | 0.5641 | 0.9565 | 0.7097 | 23 |
| Tomato - Spider mites | 0.6013 | 0.7183 | 0.6546 | 252 |

The results demonstrate why per-class evaluation is necessary. For example,
the model achieved high recall but lower precision for some classes, meaning
that it identified many true images from those classes while also assigning
images from other classes to them.

## Visual Results

### Dataset Distribution

![PlantVillage class distribution](RESULTS/plantvillage_class_distribution.png)

### Sample Images and Labels

![PlantVillage sample images](RESULTS/plantvillage_sample_images.png)

### Class Weights

![Class weights used during CNN training](RESULTS/method1_class_weights.png)

### Training and Validation Curves

![CNN training and validation curves](RESULTS/method1_training_curves.png)

### Per-Class F1-scores

![Per-class F1-scores](RESULTS/method1_per_class_f1.png)

### Raw Confusion Matrix

![Raw confusion matrix](RESULTS/method1_confusion_matrix.png)

### Normalized Confusion Matrix

![Normalized confusion matrix](RESULTS/method1_normalized_confusion_matrix.png)

### Prediction Examples

![Prediction examples](RESULTS/method1_prediction_examples.png)

## Source and AI Disclosure

### PlantVillage Dataset

**Source:**  
[PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/mohitsingh1804/plantvillage)

**Used for:**

- Dataset analysis and visualization
- Training, validation, and testing
- Evaluation of the image-classification model

**My contribution:**

- I selected the plant disease classification problem and dataset.
- I verified the dataset folder structure and the 38 class annotations.
- I examined the class distribution and identified the class imbalance.
- I created stratified training, validation, and testing subsets.
- I executed the model training and interpreted the actual results.

### TensorFlow and Keras

**Source:**  
TensorFlow and Keras Python libraries.

**Used for:**

- Image loading and preprocessing
- Data augmentation
- CNN construction
- Model training
- Test-set prediction

**My contribution:**

- I selected and reviewed the implementation settings.
- I ran the notebook from top to bottom.
- I verified the training output and model predictions.
- I retained the executed results in the submitted notebook.

### Scikit-learn

**Source:**  
Scikit-learn Python library.

**Used for:**

- Stratified dataset splitting
- Balanced class-weight calculation
- Accuracy, precision, recall, and F1-score
- Classification reports
- Raw and normalized confusion matrices

**My contribution:**

- I selected the evaluation metrics.
- I calculated class weights using only the training subset.
- I generated and reviewed the overall and per-class results.
- I interpreted the metrics based on the actual model output.

### Microsoft 365 Copilot

**Tool:**  
Microsoft 365 Copilot, based on the GPT-5 reasoning model.

**Used for:**

- Organizing the notebook workflow
- Assisting with the class-weighted CNN implementation
- Troubleshooting errors

**My contribution:**

- I reviewed the suggested code before using it.
- I ran all notebook cells and checked their outputs.
- I corrected errors and reran the affected sections.
- I verified that all 38 classes appeared in each dataset subset.
- I confirmed that the class weights were calculated from the training subset.
- I interpreted and reported the actual experimental results.

**Example of AI output that required correction:**

Several tables and plots were originally displayed in Google Colab but were
not saved as separate files. I noticed this problem when the output
verification cell reported that the expected CSV and PNG files were missing.
I corrected the problem by adding explicit `to_csv()` and `savefig()` commands
to the relevant cells. I reran those cells and the verification cell until
all expected result files were found.

Another problem was that `compute_class_weight` was initially undefined in
the active Colab runtime. I identified the issue from the `NameError` message.
I corrected it by importing `compute_class_weight` from
`sklearn.utils.class_weight` before calculating the class weights.
