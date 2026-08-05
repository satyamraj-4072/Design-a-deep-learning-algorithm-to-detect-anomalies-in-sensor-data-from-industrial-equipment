# ⚙️ Industrial Equipment Anomaly Detection using Deep Learning

A Deep Learning project for detecting anomalies in industrial equipment using multivariate sensor data. This project implements an **LSTM Autoencoder** to learn normal operating patterns from time-series sensor data and identify abnormal equipment behavior based on reconstruction error. The solution supports predictive maintenance by enabling early fault detection and reducing unexpected equipment failures.

---

## 📌 Project Overview

Industrial equipment continuously generates sensor data during operation. Detecting anomalies in these sensor readings is essential for preventing costly failures, minimizing downtime, and improving operational efficiency.

This project develops an **LSTM Autoencoder-based anomaly detection system** that learns the normal behavior of industrial machinery from historical sensor data. When the reconstruction error exceeds a predefined threshold, the observation is identified as anomalous.

---

## 🚀 Features

* Data preprocessing and normalization
* Time-series sequence generation
* LSTM Autoencoder architecture
* Reconstruction error-based anomaly detection
* Model training and validation
* Visualization of anomaly scores
* Threshold-based anomaly identification
* Predictive maintenance workflow

---

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Jupyter Notebook

---

## 📂 Project Structure

```text
Industrial_Equipment_Anomaly_Detection/
│
├── Design_a_deep_learning_algorithm_to_detect_anomalies_in_sensor_data_from_industrial_equipment.ipynb
├── README.md
└── requirements.txt
```

---

## 📊 Dataset

This project uses the **NASA C-MAPSS-1 Turbofan Engine Degradation Dataset**, available on **Kaggle**.

### Dataset Information

* **Source:** Kaggle
* **Dataset Name:** NASA C-MAPSS-1 Turbofan Engine Degradation Dataset
* **Dataset Type:** Multivariate Time-Series
* **Domain:** Predictive Maintenance & Industrial Equipment Monitoring

### Dataset Link

https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation

### Dataset Description

The dataset contains simulated sensor measurements collected from turbofan engines operating under varying conditions until system failure. Each engine is monitored across multiple operational cycles, making the dataset an industry-standard benchmark for predictive maintenance, anomaly detection, and Remaining Useful Life (RUL) estimation.

The dataset includes:

* Engine Unit ID
* Operational Cycle Number
* Three Operational Settings
* Twenty-One Sensor Measurements
* Training Dataset
* Test Dataset
* Remaining Useful Life (RUL) Labels

---

## 🧠 Model Architecture

The proposed anomaly detection model is built using an **LSTM Autoencoder** consisting of:

* Input Layer
* LSTM Encoder
* Repeat Vector
* LSTM Decoder
* TimeDistributed Dense Output Layer

The model is trained exclusively on normal operating data. During inference, abnormal sequences produce higher reconstruction errors, allowing anomalies to be detected effectively.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/industrial-equipment-anomaly-detection.git

cd industrial-equipment-anomaly-detection
```

Install the required dependencies:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn
```

---

## ▶️ Usage

1. Launch Jupyter Notebook:

```bash
jupyter notebook
```

2. Open the notebook:

```text
Design_a_deep_learning_algorithm_to_detect_anomalies_in_sensor_data_from_industrial_equipment.ipynb
```

3. Run all notebook cells sequentially to:

* Load and preprocess the dataset
* Normalize sensor readings
* Generate time-series sequences
* Train the LSTM Autoencoder
* Compute reconstruction errors
* Detect anomalous equipment behavior
* Visualize anomaly scores

---

## 📈 Model Evaluation

The model performance is evaluated using:

* Reconstruction Loss (Mean Squared Error)
* Training Loss
* Validation Loss
* Reconstruction Error Distribution
* Threshold-Based Anomaly Detection
* Time-Series Visualization of Detected Anomalies

---

## 🎯 Applications

* Predictive Maintenance
* Industrial IoT (IIoT)
* Smart Manufacturing
* Equipment Health Monitoring
* Fault Detection
* Condition-Based Maintenance
* Manufacturing Process Monitoring

---

## 📌 Future Improvements

* Real-time anomaly detection using streaming sensor data
* Dynamic threshold optimization
* Explainable AI (XAI) for anomaly interpretation
* Remaining Useful Life (RUL) prediction
* Streamlit-based interactive dashboard
* REST API deployment using Flask or FastAPI
* Edge deployment using TensorFlow Lite

---

## 🤝 Contributing

Contributions are welcome!

1. Fork this repository.
2. Create a feature branch.
3. Commit your changes.
4. Push the branch.
5. Open a Pull Request.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Satyam Raj**
