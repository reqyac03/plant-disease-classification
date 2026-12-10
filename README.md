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

## Selected Per-Class Results

Overall metrics summarize model performance, but per-class evaluation reveals which crop-and-condition categories were easier or more difficult for each method.

The complete classification reports for all 38 classes are available in the results folders. The following sections highlight selected high- and low-performing classes.

### Method 1 Selected Per-Class Results

Method 1 performed particularly well on several visually distinctive classes.

#### Strong Method 1 Classes

| Class | Precision | Recall | F1 | Test Images |
|:---|---:|---:|---:|---:|
| Corn (maize) - Common rust | 1.0000 | 0.9721 | 0.9858 | 179 |
| Corn (maize) - healthy | 0.9940 | 0.9540 | 0.9736 | 174 |
| Squash - Powdery mildew | 0.9512 | 0.9927 | 0.9715 | 275 |
| Strawberry - Leaf scorch | 0.9645 | 0.9760 | 0.9702 | 167 |
| Orange - Huanglongbing | 0.9935 | 0.9322 | 0.9619 | 826 |

#### Difficult Method 1 Classes

| Class | Precision | Recall | F1 | Test Images |
|:---|---:|---:|---:|---:|
| Tomato - Target Spot | 0.7574 | 0.7251 | 0.7409 | 211 |
| Corn (maize) - Gray leaf spot | 0.5827 | 0.9610 | 0.7255 | 77 |
| Potato - healthy | 0.5641 | 0.9565 | 0.7097 | 23 |
| Tomato - Spider mites | 0.6013 | 0.7183 | 0.6546 | 252 |

Potato - healthy had high recall but substantially lower precision. The model recovered most true Potato - healthy images but also incorrectly assigned images from other classes to that label.

Tomato - Spider mites had both lower precision and lower recall, indicating a broader difficulty distinguishing that condition from visually related tomato classes.

---

### Method 2 Selected Per-Class Results

Method 2 performed strongly when a class had a distinctive global color distribution. Its weakest results occurred when color information alone was insufficient to separate visually related conditions.

#### Strong Method 2 Classes

| Class | F1 |
|:---|---:|
| Corn (maize) - Common rust | 0.9972 |
| Corn (maize) - healthy | 0.9745 |
| Tomato - healthy | 0.9514 |
| Cherry (including sour) - healthy | 0.9318 |
| Blueberry - healthy | 0.9251 |

#### Difficult Method 2 Classes

| Class | F1 |
|:---|---:|
| Apple - Cedar apple rust | 0.3143 |
| Corn (maize) - Gray leaf spot | 0.4625 |
| Potato - healthy | 0.5205 |
| Cherry (including sour) - Powdery mildew | 0.6014 |
| Tomato - Early blight | 0.6307 |

The result for Tomato - healthy is a useful example of how the methods behaved differently. Method 2 achieved an F1-score of 0.9514 for this class, compared with 0.7611 for Method 1. This suggests that the global color distribution was especially useful for identifying many healthy tomato leaves.

However, Method 2 achieved only 0.3143 F1 for Apple - Cedar apple rust. This indicates that similar global color values can occur across different conditions even when their lesion placement, texture, or shape differs.

### Method 2 Largest Class Confusions

| True Class | Most Common Incorrect Prediction | Confused Images | Test Images | Confusion Proportion |
|:---|:---|---:|---:|---:|
| Corn - Gray leaf spot | Corn - Northern Leaf Blight | 29 | 77 | 37.66% |
| Cherry - Powdery mildew | Apple - Cedar apple rust | 40 | 158 | 25.32% |
| Apple - Cedar apple rust | Cherry - Powdery mildew | 7 | 41 | 17.07% |
| Corn - Northern Leaf Blight | Corn - Gray leaf spot | 23 | 147 | 15.65% |

The reciprocal confusion between Corn - Gray leaf spot and Corn - Northern Leaf Blight shows a limitation of global color histograms. The two conditions can have similar color distributions even when the spatial shapes and arrangements of their symptoms differ.

The reciprocal confusion between Cherry - Powdery mildew and Apple - Cedar apple rust provides another example of why color distribution alone does not always contain enough information for disease classification.

---

### Method 3 Selected Per-Class Results

Method 3 achieved the strongest per-class performance. Several classes reached a perfect F1-score of 1.0000 on the test subset.

#### Strong Method 3 Classes

| Class | F1 |
|:---|---:|
| Squash - Powdery mildew | 1.0000 |
| Strawberry - healthy | 1.0000 |
| Grape - healthy | 1.0000 |
| Cherry (including sour) - healthy | 1.0000 |
| Blueberry - healthy | 1.0000 |

#### Difficult Method 3 Classes

| Class | F1 |
|:---|---:|
| Tomato - Target Spot | 0.8578 |
| Corn (maize) - Gray leaf spot | 0.8621 |
| Tomato - Early blight | 0.8741 |
| Tomato - healthy | 0.8782 |
| Corn (maize) - Northern Leaf Blight | 0.9058 |

Even the lowest Method 3 class F1-score remained above 0.85. The remaining weaker categories were concentrated among visually related tomato and corn conditions.

### Method 3 Largest Class Confusions

| True Class | Most Common Incorrect Prediction | Confused Images | Test Images | Confusion Proportion |
|:---|:---|---:|---:|---:|
| Tomato - Target Spot | Tomato - healthy | 35 | 211 | 16.59% |
| Corn - Northern Leaf Blight | Corn - Gray leaf spot | 21 | 147 | 14.29% |
| Tomato - Early blight | Tomato - Late blight | 15 | 150 | 10.00% |
| Tomato - Spider mites | Tomato - healthy | 16 | 252 | 6.35% |
| Peach - healthy | Apple - healthy | 3 | 54 | 5.56% |

Most of the largest Method 3 confusions occurred between conditions affecting the same crop. This indicates that the model generally recognized the crop correctly but sometimes had difficulty distinguishing closely related disease patterns.

## Error Analysis of the Best Method

Method 3 was the highest-ranked method and was therefore used for the required manual error analysis.

The fine-tuned ResNet50 incorrectly classified 214 of the 8,146 test images. Ten diverse high-confidence errors were selected for manual examination. One example was selected from each of ten different true-to-predicted error pairs.

The selected examples are stored in:

- `results/method3/method3_ten_error_samples.png`
- `results/method3/method3_ten_error_samples.csv`
- `results/method3/method3_manual_error_analysis_template.csv`

### Ten Selected Misclassifications

| Sample | True Class | Predicted Class | General Observation |
|---:|:---|:---|:---|
| 1 | Tomato - Late blight | Tomato - healthy | Visible symptoms were limited or subtle across much of the leaf. |
| 2 | Corn - Northern Leaf Blight | Corn - Gray leaf spot | The image contained lesion patterns that overlapped visually with another corn condition. |
| 3 | Tomato - Yellow Leaf Curl Virus | Tomato - Spider mites | The leaf showed distortion and discoloration that could resemble another tomato stress pattern. |
| 4 | Tomato - Early blight | Tomato - Late blight | Both labels represent tomato blight conditions with overlapping dark damaged regions. |
| 5 | Tomato - Target Spot | Tomato - healthy | Much of the visible leaf remained green, while affected regions occupied a smaller area. |
| 6 | Tomato - Late blight | Tomato - Septoria leaf spot | Localized damaged regions resembled another tomato leaf-spot condition. |
| 7 | Tomato - Bacterial spot | Tomato - Target Spot | The image contained localized spots that could support either tomato lesion label. |
| 8 | Tomato - Spider mites | Tomato - healthy | The symptoms were subtle relative to the larger healthy-looking green area. |
| 9 | Corn - Common rust | Corn - Northern Leaf Blight | The corn leaf contained elongated or localized markings shared by multiple corn classes. |
| 10 | Tomato - Early blight | Tomato - healthy | The leaf contained large green areas and less visually dominant disease evidence. |

These observations describe visible image characteristics and model behavior within the dataset. They are not independent biological diagnoses.

### Failure Patterns

The ten selected errors can be grouped into five recurring patterns.

#### 1. Similar Conditions on the Same Crop

Several errors occurred between diseases affecting the same crop:

- Tomato - Early blight predicted as Tomato - Late blight
- Tomato - Late blight predicted as Tomato - Septoria leaf spot
- Tomato - Bacterial spot predicted as Tomato - Target Spot
- Corn - Northern Leaf Blight predicted as Corn - Gray leaf spot
- Corn - Common rust predicted as Corn - Northern Leaf Blight

These classes share the same general leaf structure and may contain overlapping visible features such as discoloration, spots, or damaged regions. The model therefore had to distinguish the disease primarily from symptom details rather than from crop appearance.

#### 2. Diseased Leaves Predicted as Healthy

Several diseased examples were predicted as healthy:

- Tomato - Late blight predicted as Tomato - healthy
- Tomato - Target Spot predicted as Tomato - healthy
- Tomato - Spider mites predicted as Tomato - healthy
- Tomato - Early blight predicted as Tomato - healthy

In these examples, much of the visible leaf remained green or the symptoms occupied a limited part of the image. The model may have given greater importance to the larger healthy-looking region than to smaller affected areas.

#### 3. Subtle or Localized Symptoms

Some selected leaves contained symptoms that were faint, small, or concentrated in one part of the leaf. When evidence was limited, the overall image could resemble a healthy leaf or another condition with similar localized damage.

#### 4. Overlapping Lesion Appearance

Different disease labels sometimes contained similar spots, discoloration, edge damage, or dark regions. The model could recognize that the leaf was abnormal while still selecting the incorrect disease label.

#### 5. Image Presentation Differences

The selected errors varied in:

- Leaf size within the frame
- Orientation
- Cropping
- Shadows
- Background exposure
- Symptom location
- Amount of visible healthy tissue

These presentation differences may have influenced the learned representation in addition to the disease-related features.

### Confidence of the Selected Errors

The selected examples had prediction confidence values of approximately 0.993 to 1.000. Therefore, the model was not merely uncertain about these cases. It assigned very high probability to an incorrect class.

This shows that softmax confidence should not automatically be interpreted as correctness. A model can be highly confident when visually related conditions share features or when the training data reinforces an incorrect decision boundary.

## Per-Class Analysis Conclusion

The per-class results reinforce the overall method ranking:

- Method 2 performed well for classes distinguishable through global color but struggled when spatial disease patterns were important.
- Method 1 improved performance by learning spatial image features directly from PlantVillage.
- Method 3 produced the strongest and most balanced per-class results through pretrained features and partial fine-tuning.
- The remaining Method 3 errors were concentrated among visually related conditions, especially tomato and corn classes.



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
