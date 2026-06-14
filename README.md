# 🧬 Breast Cancer Prediction using Machine Learning & Deep Learning

## 📌 Project Overview
This project focuses on building and deploying machine learning and deep learning models to predict whether a breast tumor is **malignant** or **benign** based on 30 cellular features. The workflow includes data preprocessing, exploratory data analysis (EDA), model training (ANN & RNN), evaluation, and deployment using **Gradio**.
https://034da140d67266e3fe.gradio.live/
<img width="1920" height="3598" alt="image" src="https://github.com/user-attachments/assets/effe8fb3-4fc4-4a42-8faa-d22490ce63fc" />

---

## 📊 Dataset Information
- **Source:** `sklearn.datasets` (Breast Cancer Wisconsin Dataset)
- **Samples:** 569
- **Features:** 30 numerical features
- **Target Variable:**
  - `0` → Malignant
  - `1` → Benign

---

## 🧹 Data Preprocessing

- Loaded dataset using `sklearn.datasets`
- Checked dataset structure using:
  - `data.head()`
  - `data.shape`
  - `data.info()`
  - `data.describe()`
- Verified missing values using `data.isna().sum()` (no missing values found)
- Confirmed all features are numerical (`float64`) and label is (`int64`)

---

## 📊 Exploratory Data Analysis (EDA)

### 🔹 Class Distribution
- Benign cases: **357**
- Malignant cases: **212**

### 🔹 Feature Analysis
- Histograms plotted for all 30 features grouped by class
- Mean feature comparison using `groupby('label').mean()`

### 🔹 Outlier Detection
- Individual boxplots for each feature
- Combined boxplot using melted dataset for global view

### 🔹 Feature Relationships
- Pairplot (subset of 8 features) used to visualize:
  - Feature correlations
  - Class clustering patterns

---

## ⚙️ Data Preparation

- Split dataset into:
  - **X (features)**
  - **y (target label)**
- Train-test split:
  - 80% training
  - 20% testing
- Feature scaling using `StandardScaler`
  - Standardized data to improve neural network performance
- Verified scaling using before/after distribution plots

---

## 🤖 Model Development

Two deep learning models were implemented:

---

### 🔸 1. Artificial Neural Network (ANN)

- **Architecture:**
  - Input Layer: 32 neurons (ReLU)
  - Hidden Layer: 16 neurons (ReLU)
  - Output Layer: 1 neuron (Sigmoid)

- **Compilation:**
  - Optimizer: Adam
  - Loss: Binary Crossentropy
  - Metric: Accuracy

- **Training:**
  - Epochs: 50
  - Batch Size: 32
  - Validation Split: 20%

- **Performance:**
  - Test Accuracy: **0.9649**
  - Test Loss: **0.0819**

---

### 🔸 2. Recurrent Neural Network (RNN - LSTM)

- **Input Shape:** Reshaped to (1 timestep, 30 features)

- **Architecture:**
  - LSTM Layer: 50 units (ReLU)
  - Output Layer: 1 neuron (Sigmoid)

- **Compilation:**
  - Optimizer: Adam
  - Loss: Binary Crossentropy
  - Metric: Accuracy

- **Training:**
  - Epochs: 50
  - Batch Size: 32
  - Validation Split: 20%

- **Performance:**
  - Test Accuracy: **0.9737**
  - Test Loss: **0.0682**

👉 The RNN model performed slightly better than the ANN.

---

## 🌐 Model Deployment (Gradio)

- Built interactive UI using **Gradio**
- Created prediction function:
  - Accepts 30 numerical inputs
  - Applies scaling using `StandardScaler`
  - Reshapes input for LSTM model
  - Outputs:
    - Prediction: Malignant / Benign
    - Probability score

- Dynamic input fields generated using `gr.Number`
- Deployed using:
  ```python
  gr.Interface(...).launch(share=True)
