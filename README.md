# 🔢 MNIST Digit Classification Using ANN

A Deep Learning project that uses an **Artificial Neural Network (ANN)** to classify handwritten digits from the MNIST dataset.

## 📌 Project Overview

This project implements an Artificial Neural Network using **TensorFlow and Keras** to recognize handwritten digits from **0 to 9**.

The project covers:

* Dataset loading
* Data preprocessing
* Train-test splitting
* One-hot encoding
* ANN model creation
* Model training
* Model evaluation
* Performance visualization
* Model saving and loading
* Digit prediction

## 🧠 Model Architecture

The ANN consists of the following layers:

```text
Input Layer
    ↓
Batch Normalization
    ↓
Dropout
    ↓
Dense Layer - 64 neurons
    ↓
Batch Normalization
    ↓
Dropout
    ↓
Dense Layer - 32 neurons
    ↓
Batch Normalization
    ↓
Dropout
    ↓
Dense Layer - 16 neurons
    ↓
Batch Normalization
    ↓
Output Layer - 10 neurons
```

The hidden layers use **ReLU** activation, while the output layer uses **Softmax** for multi-class digit classification.

## 📊 Dataset

The project uses the **MNIST handwritten digit dataset** in CSV format.

Each image contains:

* `28 × 28` pixels
* `784` pixel features
* 10 possible classes (`0–9`)

The first column represents the digit label, while the remaining columns contain pixel values.

## ⚙️ Data Preprocessing

The dataset is divided into input features and labels.

```python
X = data.iloc[:, 1:]
y = data.iloc[:, 0]
```

The data is then divided into training and testing sets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

Labels are converted into categorical format using one-hot encoding:

```python
y_train = to_categorical(y_train, num_classes=10)
y_test = to_categorical(y_test, num_classes=10)
```

## 🏗️ Model Configuration

| Parameter         | Value                     |
| ----------------- | ------------------------- |
| Model             | Artificial Neural Network |
| Optimizer         | Adam                      |
| Learning Rate     | 0.001                     |
| Loss Function     | Categorical Cross-Entropy |
| Epochs            | 10                        |
| Batch Size        | 32                        |
| Output Classes    | 10                        |
| Hidden Activation | ReLU                      |
| Output Activation | Softmax                   |

## 📈 Training

The model is trained for **10 epochs** with a batch size of **32**.

```python
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)
```

Training and validation performance are monitored during the training process.

## 📉 Performance Visualization

The project visualizes:

### Accuracy

Training and validation accuracy are plotted to observe model performance.

### Loss

Training and validation loss are plotted to analyze the learning process.

```python
plt.plot(history['accuracy'], label='accuracy')
plt.plot(history['val_accuracy'], label='val_accuracy')
```

## 🧪 Model Evaluation

The model is evaluated using the test dataset.

```python
model.evaluate(X_test, y_test)
```

The model uses the following metrics:

* Accuracy
* Precision
* Recall
* Loss

## 💾 Save the Model

The trained model is saved using the Keras format:

```python
model.save("model.keras")
```

The saved model can be loaded again:

```python
loaded_model = keras.models.load_model("model.keras")
```

## 🔍 Prediction

The trained ANN can be used to predict handwritten digits.

```python
pred = model.predict(
    data.iloc[5000, 1:].to_numpy().reshape(1, -1)
)
```

The predicted class can be obtained using:

```python
np.argmax(pred)
```

The output represents one of the ten digit classes:

```text
0 1 2 3 4 5 6 7 8 9
```

## 📁 Project Structure

```text
ANN-MNIST-Digit-Classification/
│
├── ANN_Minist_data_set.ipynb
├── model.keras
├── README.md
└── requirements.txt
```

## 🛠️ Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* Pillow

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/ANN-MNIST-Digit-Classification.git
```

Navigate to the project directory:

```bash
cd ANN-MNIST-Digit-Classification
```

Install the required libraries:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn pillow
```

## ▶️ How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Open `ANN_Minist_data_set.ipynb`.
4. Make sure the MNIST dataset is available.
5. Run the notebook cells sequentially.
6. Train and evaluate the ANN model.
7. Test the model using digit predictions.

## 🎯 Learning Outcomes

This project demonstrates practical knowledge of:

* Artificial Neural Networks
* Deep Learning
* Multi-class classification
* MNIST digit recognition
* Data preprocessing
* Train-test splitting
* One-hot encoding
* Dense neural networks
* Batch Normalization
* Dropout
* ReLU activation
* Softmax activation
* Adam optimization
* Model evaluation
* Model saving and loading

## 🔮 Future Improvements

Possible improvements include:

* Implementing CNN for better image classification
* Adding a confusion matrix
* Adding a classification report
* Hyperparameter tuning
* Comparing different optimizers
* Building a Streamlit web application
* Creating a handwritten digit drawing interface
* Deploying the trained model online

## 📚 Project Category

**Deep Learning | Artificial Neural Network | Computer Vision | Multi-Class Classification**

## 👨‍💻 Author

**Muneeb Farid**

AI Engineer

GitHub:
https://github.com/itxmuneebfarid

LinkedIn:
https://www.linkedin.com/in/muneeb-farid-ai-engineer/

## ⭐ Support

If you found this project useful, please give the repository a ⭐ on GitHub.
