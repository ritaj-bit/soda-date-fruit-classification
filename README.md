# SODA Challenge: Date Fruit Image Classification

Course project for **Machine Learning for Data Science (DS2401)**, Department of Data Science, College of Computing, Umm Al-Qura University. May 2026 – Jun 2026. Team of 4.

## Overview
The goal is to classify date fruit images into 13 classes using classical machine learning and deep learning, and to compare which approach performs best.

- Data source: [SODA Challenge on Kaggle](https://www.kaggle.com/competitions/soda-challenge)
- Training set: 1,829 images. Test set: 784 images.
- Classes are balanced, with about 141 images per class. No missing or duplicate rows.

## Methods
**Preprocessing**
- BGR to RGB conversion and resizing to 224 × 224 (ResNet50 input size)
- Pixel normalisation from [0, 255] to [0, 1]
- Stratified 80/20 train–validation split
- Data augmentation (rotation, zoom, horizontal flip, width/height shifts)

**Models**
1. Random Forest, trained on ResNet50-extracted features (2048-dim)
2. XGBoost, trained on ResNet50-extracted features (2048-dim)
3. ResNet50 transfer learning (ImageNet weights, frozen convolutional layers, new classification layers, Dropout 0.5, EarlyStopping)

**Evaluation:** accuracy, classification report (precision, recall, F1) and confusion matrix.

## Results
| Model | Input | Validation accuracy |
|---|---|---|
| ResNet50 transfer learning | Raw images (224×224×3) | **56.28%** |
| XGBoost | ResNet50 features (2048-dim) | 50.00% |
| Random Forest | ResNet50 features (2048-dim) | 46.99% |

ResNet50 transfer learning performed best. Overall accuracy is moderate because of the small dataset (1,829 images) and the high visual similarity between some date varieties. K-fold cross-validation was not applied due to computational constraints.

## My contribution
I was responsible for the image preprocessing pipeline:
- loading and resizing images
- normalising pixel values
- fixing label ranges
- the stratified train–validation split
- extracting features with the pretrained ResNet50 model (used as input to Random Forest and XGBoost)

## Tools
Python, TensorFlow/Keras, OpenCV, scikit-learn, XGBoost, NumPy, Pandas, Matplotlib, Seaborn, Google Colab

## Repository contents
- `project_final_machine_learning.pdf`: full project report
- Notebook / code files: (see files above)

## Dataset note
The dataset is not included in this repository. Please download it from the Kaggle competition page linked above.
