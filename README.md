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

Three genuinely different classification methods were implemented and compared:

1. A class-weighted convolutional neural network trained from scratch
2. Manually engineered RGB color-histogram features with a fully connected neural network
3. Transfer learning with an ImageNet-pretrained ResNet50 model

All three methods were evaluated on the same test subset using accuracy, macro precision, macro recall, macro F1-score, and weighted F1-score.

This system was developed as an academic computer vision project. It should not be treated as a replacement for professional agricultural diagnosis.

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

## Shared Experimental Setup

To support a fair comparison, the three methods used the same:

- PlantVillage color-image collection
- Alphabetical mapping of the 38 class labels
- Stratified 70/15/15 dataset split
- Random seed of `42`
- Training, validation, and testing image assignments
- Balanced class weights calculated from the training subset only
- Untouched validation and testing distributions
- Primary evaluation metrics

No image appeared in more than one subset. Verification checks were included in the notebooks to confirm that the training, validation, and testing paths were mutually exclusive and collectively contained all 54,305 images.

## Class Imbalance

The PlantVillage class distribution is substantially imbalanced. The largest class contains thousands of images, while the smallest class contains fewer than 200 images. As a result, overall accuracy alone may hide weak performance on underrepresented classes.

Balanced class weights were calculated using only the training labels. Smaller classes received larger weights during optimization, while larger classes received smaller weights.

Class weights were used during training for all three methods. The validation and testing subsets retained their original class distributions and were not oversampled or artificially balanced.

The following imbalance-aware evaluation outputs are included:

- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Raw confusion matrix
- Normalized confusion matrix

## Evaluation Metrics

The three methods were evaluated using the following principal metrics:

- **Accuracy:** The proportion of test images assigned the correct class.
- **Macro precision:** Precision calculated separately for each class and averaged with equal importance given to all 38 classes.
- **Macro recall:** Recall calculated separately for each class and averaged with equal importance given to all 38 classes.
- **Macro F1-score:** The class-level F1-scores averaged with equal weight given to every class.
- **Weighted F1-score:** The class-level F1-scores averaged according to the number of test images in each class.

Macro F1-score was used as the principal imbalance-aware metric for ranking the three methods. Accuracy and the remaining metrics were considered together when interpreting overall performance.

## Method 1: Class-Weighted Small CNN

Method 1 is a convolutional neural network trained from scratch. It serves
as the project's baseline deep-learning method and does not use pretrained
weights.

The architecture contains four convolutional blocks with:

- Convolutional layers
- ReLU activation
- Batch normalization
- Max pooling
  
The training images are augmented using horizontal flipping, rotation, zoom,
and contrast changes. Balanced class weights increase the training importance of underrepresented classes.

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


## Method 1 Test Results

| Method | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|:---|---:|---:|---:|---:|
| Small CNN with class-weighted training | 0.8858 | 0.8602 | 0.8980 | 0.8695 |

Method 1 achieved 88.58% test accuracy and a macro F1-score of 0.8695. Its macro recall of 0.8980 was higher than its macro precision, indicating that the class-weighted model recovered a large proportion of examples across the 38 classes but produced more false-positive assignments for some classes.

## Method 2: RGB Color Histograms with a Fully Connected Neural Network
 
### Method Overview
 
Method 2 uses manually engineered RGB color-histogram features rather than learning spatial filters directly from image pixels.
 
For each image, a normalized histogram is calculated separately for the red, green, and blue channels. Each channel uses 32 bins, producing:
 
```text
32 red features + 32 green features + 32 blue features = 96 total features
```
 
Each channel histogram is normalized independently so that its values sum to 1. The three histograms are concatenated into a 96-dimensional feature vector.
 
A fully connected neural network then uses these features to predict one of the 38 PlantVillage classes. Because the feature vector summarizes global color distribution, Method 2 does not preserve the location, shape, or spatial arrangement of visible symptoms.
 
### Method 2 Architecture
 
```text
96 RGB histogram features
↓
Dense layer with 256 units and ReLU
↓
Batch normalization
↓
40% dropout
↓
Dense layer with 128 units and ReLU
↓
Batch normalization
↓
30% dropout
↓
38-class softmax output
```
 
### Method 2 Implementation Details
 
| Setting | Value |
|:---|:---|
| Input representation | Normalized RGB color histograms |
| Histogram bins per channel | 32 |
| Total extracted features | 96 |
| Number of classes | 38 |
| Classifier | Fully connected neural network |
| Hidden layers | 256 and 128 units |
| Activation | ReLU |
| Output activation | Softmax |
| Batch size | 128 |
| Maximum epochs | 30 |
| Completed epochs | 30 |
| Best epoch by validation loss | 30 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Regularization | Batch normalization and dropout |
| Imbalance strategy | Balanced class weights |
| Class-weight source | Training subset only |
| Callbacks | Early stopping, ReduceLROnPlateau, and model checkpointing |
| Model parameters | 64,166 |
| Random seed | 42 |
| Training time | 0.77 minutes |
 
Feature extraction was performed separately for the training, validation, and testing paths. The resulting feature matrices had the following shapes:
 
| Subset | Feature Matrix Shape |
|:---|:---|
| Training | `(38,013, 96)` |
| Validation | `(8,146, 96)` |
| Testing | `(8,146, 96)` |
 
The extracted feature archive was backed up to Google Drive but excluded from GitHub because it is a generated file that can be reproduced by running the notebook.
 
### Method 2 Test Results
 
| Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 0.8124 | 0.7500 | 0.8122 | 0.7703 | 0.8159 |
 
Method 2 achieved 81.24% test accuracy and a macro F1-score of 0.7703. It ranked below Method 1 across all principal metrics.
 
The result shows that global RGB color information is useful for distinguishing many PlantVillage classes, but it is less effective than directly learned convolutional features. Diseases with similar overall colors can remain difficult to distinguish when lesion shape, texture, and spatial location are removed from the representation.
 
---
 
## Method 3: ResNet50 Transfer Learning
 
### Method Overview
 
Method 3 uses transfer learning with ResNet50 pretrained on ImageNet. The original ImageNet classification head is removed and replaced with a new classification head for the 38 PlantVillage classes.
 
The method uses a two-stage training strategy:
 
1. **Stage 1:** Freeze the complete pretrained ResNet50 backbone and train only the new 38-class classification head.
2. **Stage 2:** Unfreeze the final portion of the backbone and fine-tune it using a much smaller learning rate.
 
This approach preserves general visual features learned from ImageNet while allowing the later ResNet50 layers to adapt to PlantVillage leaf and disease patterns.
 
### Method 3 Architecture
 
```text
224 × 224 RGB image
↓
Training-only data augmentation
↓
ResNet50-specific input preprocessing
↓
ImageNet-pretrained ResNet50 backbone
↓
Global average pooling
↓
40% dropout
↓
38-class softmax output
```
 
Data augmentation was applied before ResNet50 preprocessing and included:
 
- Horizontal and vertical flipping
- Rotation
- Zoom
- Contrast adjustment
 
### Stage 1: Frozen Backbone
 
During Stage 1, all ResNet50 backbone parameters were frozen. Only the new 38-class output layer was trainable.
 
| Setting | Value |
|:---|:---|
| Backbone | ResNet50 |
| Pretrained weights | ImageNet |
| Backbone state | Completely frozen |
| Input image size | 224 × 224 RGB |
| Batch size | 32 |
| Maximum epochs | 10 |
| Completed epochs | 10 |
| Best epoch by validation loss | 9 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Best validation loss | 0.1339 |
| Best recorded validation accuracy | 0.9564 |
| Training time | 33.30 minutes |
 
### Stage 2: Partial Fine-Tuning
 
During Stage 2, the final 30 backbone layers were considered for fine-tuning. Batch-normalization layers remained frozen, leaving 21 backbone layers trainable.
 
| Setting | Value |
|:---|:---|
| Final backbone layers considered | 30 |
| Trainable backbone layers | 21 |
| BatchNormalization layers | Frozen |
| Maximum fine-tuning epochs | 8 |
| Completed fine-tuning epochs | 8 |
| Best fine-tuning epoch | 8 |
| Fine-tuning learning rate | 0.00001 |
| Best validation loss | 0.0683 |
| Best recorded validation accuracy | 0.9790 |
| Fine-tuning time | 31.62 minutes |
 
Stage 2 reduced the best validation loss from 0.1339 to 0.0683. Therefore, the partially fine-tuned Stage 2 checkpoint was selected before the test set was evaluated.
 
### Method 3 Model Size and Training Summary
 
| Setting | Value |
|:---|:---|
| Total parameters | 23,665,574 |
| Stage 1 trainable parameters | 77,862 |
| Fine-tuning trainable parameters | 14,506,534 |
| Fine-tuning frozen parameters | 9,159,040 |
| Total completed epochs | 18 |
| Total training time | 64.92 minutes |
| Selected checkpoint | Stage 2 partially fine-tuned ResNet50 |
 
The model checkpoints were stored in Google Drive and excluded from GitHub. The Stage 1 checkpoint was approximately 96 MB, while the Stage 2 checkpoint was approximately 211 MB.
 
### Method 3 Test Results
 
| Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 0.9737 | 0.9713 | 0.9698 | 0.9694 | 0.9739 |
 
Method 3 achieved 97.37% test accuracy and a macro F1-score of 0.9694. It produced the strongest result across every principal evaluation metric.
 
The strong performance indicates that the pretrained ResNet50 features transferred effectively to the PlantVillage classification task. Partial fine-tuning further adapted the final portion of the pretrained model to the visual patterns in the leaf images.
 
---
 
## Method Differences
 
The three methods differ in how they represent and learn visual information:
 
| Method | Feature Representation | Spatial Information | Pretrained Features | Model Complexity |
|:---|:---|:---:|:---:|:---|
| Method 1: Small CNN | Features learned directly from PlantVillage images | Yes | No | Moderate |
| Method 2: RGB histograms + MLP | Manually engineered global color distributions | No | No | Low |
| Method 3: Fine-tuned ResNet50 | Deep pretrained and task-adapted visual features | Yes | Yes | High |
 
Method 2 is the fastest and smallest approach but discards spatial structure. Method 1 learns spatial features directly from the project dataset. Method 3 combines spatial feature learning with knowledge transferred from large-scale pretraining.

## Method 2: RGB Color Histograms with a Fully Connected Neural Network
 
### Method Overview
 
Method 2 uses manually engineered RGB color-histogram features rather than learning spatial filters directly from image pixels.
 
For each image, a normalized histogram is calculated separately for the red, green, and blue channels. Each channel uses 32 bins, producing:
 
```text
32 red features + 32 green features + 32 blue features = 96 total features
```
 
Each channel histogram is normalized independently so that its values sum to 1. The three histograms are concatenated into a 96-dimensional feature vector.
 
A fully connected neural network then uses these features to predict one of the 38 PlantVillage classes. Because the feature vector summarizes global color distribution, Method 2 does not preserve the location, shape, or spatial arrangement of visible symptoms.
 
### Method 2 Architecture
 
```text
96 RGB histogram features
↓
Dense layer with 256 units and ReLU
↓
Batch normalization
↓
40% dropout
↓
Dense layer with 128 units and ReLU
↓
Batch normalization
↓
30% dropout
↓
38-class softmax output
```
 
### Method 2 Implementation Details
 
| Setting | Value |
|:---|:---|
| Input representation | Normalized RGB color histograms |
| Histogram bins per channel | 32 |
| Total extracted features | 96 |
| Number of classes | 38 |
| Classifier | Fully connected neural network |
| Hidden layers | 256 and 128 units |
| Activation | ReLU |
| Output activation | Softmax |
| Batch size | 128 |
| Maximum epochs | 30 |
| Completed epochs | 30 |
| Best epoch by validation loss | 30 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Regularization | Batch normalization and dropout |
| Imbalance strategy | Balanced class weights |
| Class-weight source | Training subset only |
| Callbacks | Early stopping, ReduceLROnPlateau, and model checkpointing |
| Model parameters | 64,166 |
| Random seed | 42 |
| Training time | 0.77 minutes |
 
Feature extraction was performed separately for the training, validation, and testing paths. The resulting feature matrices had the following shapes:
 
| Subset | Feature Matrix Shape |
|:---|:---|
| Training | `(38,013, 96)` |
| Validation | `(8,146, 96)` |
| Testing | `(8,146, 96)` |
 
The extracted feature archive was backed up to Google Drive but excluded from GitHub because it is a generated file that can be reproduced by running the notebook.
 
### Method 2 Test Results
 
| Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 0.8124 | 0.7500 | 0.8122 | 0.7703 | 0.8159 |
 
Method 2 achieved 81.24% test accuracy and a macro F1-score of 0.7703. It ranked below Method 1 across all principal metrics.
 
The result shows that global RGB color information is useful for distinguishing many PlantVillage classes, but it is less effective than directly learned convolutional features. Diseases with similar overall colors can remain difficult to distinguish when lesion shape, texture, and spatial location are removed from the representation.
 
---
 
## Method 3: ResNet50 Transfer Learning
 
### Method Overview
 
Method 3 uses transfer learning with ResNet50 pretrained on ImageNet. The original ImageNet classification head is removed and replaced with a new classification head for the 38 PlantVillage classes.
 
The method uses a two-stage training strategy:
 
1. **Stage 1:** Freeze the complete pretrained ResNet50 backbone and train only the new 38-class classification head.
2. **Stage 2:** Unfreeze the final portion of the backbone and fine-tune it using a much smaller learning rate.
 
This approach preserves general visual features learned from ImageNet while allowing the later ResNet50 layers to adapt to PlantVillage leaf and disease patterns.
 
### Method 3 Architecture
 
```text
224 × 224 RGB image
↓
Training-only data augmentation
↓
ResNet50-specific input preprocessing
↓
ImageNet-pretrained ResNet50 backbone
↓
Global average pooling
↓
40% dropout
↓
38-class softmax output
```
 
Data augmentation was applied before ResNet50 preprocessing and included:
 
- Horizontal and vertical flipping
- Rotation
- Zoom
- Contrast adjustment
 
### Stage 1: Frozen Backbone
 
During Stage 1, all ResNet50 backbone parameters were frozen. Only the new 38-class output layer was trainable.
 
| Setting | Value |
|:---|:---|
| Backbone | ResNet50 |
| Pretrained weights | ImageNet |
| Backbone state | Completely frozen |
| Input image size | 224 × 224 RGB |
| Batch size | 32 |
| Maximum epochs | 10 |
| Completed epochs | 10 |
| Best epoch by validation loss | 9 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Best validation loss | 0.1339 |
| Best recorded validation accuracy | 0.9564 |
| Training time | 33.30 minutes |
 
### Stage 2: Partial Fine-Tuning
 
During Stage 2, the final 30 backbone layers were considered for fine-tuning. Batch-normalization layers remained frozen, leaving 21 backbone layers trainable.
 
| Setting | Value |
|:---|:---|
| Final backbone layers considered | 30 |
| Trainable backbone layers | 21 |
| BatchNormalization layers | Frozen |
| Maximum fine-tuning epochs | 8 |
| Completed fine-tuning epochs | 8 |
| Best fine-tuning epoch | 8 |
| Fine-tuning learning rate | 0.00001 |
| Best validation loss | 0.0683 |
| Best recorded validation accuracy | 0.9790 |
| Fine-tuning time | 31.62 minutes |
 
Stage 2 reduced the best validation loss from 0.1339 to 0.0683. Therefore, the partially fine-tuned Stage 2 checkpoint was selected before the test set was evaluated.
 
### Method 3 Model Size and Training Summary
 
| Setting | Value |
|:---|:---|
| Total parameters | 23,665,574 |
| Stage 1 trainable parameters | 77,862 |
| Fine-tuning trainable parameters | 14,506,534 |
| Fine-tuning frozen parameters | 9,159,040 |
| Total completed epochs | 18 |
| Total training time | 64.92 minutes |
| Selected checkpoint | Stage 2 partially fine-tuned ResNet50 |
 
The model checkpoints were stored in Google Drive and excluded from GitHub. The Stage 1 checkpoint was approximately 96 MB, while the Stage 2 checkpoint was approximately 211 MB.
 
### Method 3 Test Results
 
| Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|---:|
| 0.9737 | 0.9713 | 0.9698 | 0.9694 | 0.9739 |
 
Method 3 achieved 97.37% test accuracy and a macro F1-score of 0.9694. It produced the strongest result across every principal evaluation metric.
 
The strong performance indicates that the pretrained ResNet50 features transferred effectively to the PlantVillage classification task. Partial fine-tuning further adapted the final portion of the pretrained model to the visual patterns in the leaf images.
 
---
 
## Method Differences
 
The three methods differ in how they represent and learn visual information:
 
| Method | Feature Representation | Spatial Information | Pretrained Features | Model Complexity |
|:---|:---|:---:|:---:|:---|
| Method 1: Small CNN | Features learned directly from PlantVillage images | Yes | No | Moderate |
| Method 2: RGB histograms + MLP | Manually engineered global color distributions | No | No | Low |
| Method 3: Fine-tuned ResNet50 | Deep pretrained and task-adapted visual features | Yes | Yes | High |
 
Method 2 is the fastest and smallest approach but discards spatial structure. Method 1 learns spatial features directly from the project dataset. Method 3 combines spatial feature learning with knowledge transferred from large-scale pretraining.

## Final Results

All three methods were evaluated on the same untouched test subset containing 8,146 images. The methods were ranked using macro F1-score as the principal imbalance-aware metric.

### Official Three-Method Comparison

| Rank | Method | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Method 3: Fine-tuned ResNet50 | 0.9737 | 0.9713 | 0.9698 | 0.9694 | 0.9739 |
| 2 | Method 1: Class-weighted small CNN | 0.8858 | 0.8602 | 0.8980 | 0.8695 | 0.8882 |
| 3 | Method 2: RGB histograms + MLP | 0.8124 | 0.7500 | 0.8122 | 0.7703 | 0.8159 |

Method 3 ranked first across every reported metric. Method 1 ranked second, while Method 2 ranked third.

![Test-set comparison of all three methods](results/method3/three_methods_comparison.png)


## Method 3 Performance Improvements

The following table shows the absolute score differences between Method 3 and the other two methods.

| Comparison | Accuracy Difference | Macro Precision Difference | Macro Recall Difference | Macro F1 Difference | Weighted F1 Difference |
|:---|---:|---:|---:|---:|---:|
| Method 3 minus Method 1 | +0.0879 | +0.1111 | +0.0718 | +0.0999 | +0.0857 |
| Method 3 minus Method 2 | +0.1613 | +0.2213 | +0.1576 | +0.1991 | +0.1580 |

Compared with Method 1, Method 3 improved test accuracy by 0.0879 and macro F1-score by 0.0999.

Compared with Method 2, Method 3 improved test accuracy by 0.1613 and macro F1-score by 0.1991.

## Method 3 Performance Improvements

The following table shows the absolute score differences between Method 3 and the other two methods.

| Comparison | Accuracy Difference | Macro Precision Difference | Macro Recall Difference | Macro F1 Difference | Weighted F1 Difference |
|:---|---:|---:|---:|---:|---:|
| Method 3 minus Method 1 | +0.0879 | +0.1111 | +0.0718 | +0.0999 | +0.0857 |
| Method 3 minus Method 2 | +0.1613 | +0.2213 | +0.1576 | +0.1991 | +0.1580 |

Compared with Method 1, Method 3 improved test accuracy by 0.0879 and macro F1-score by 0.0999.

Compared with Method 2, Method 3 improved test accuracy by 0.1613 and macro F1-score by 0.1991.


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
