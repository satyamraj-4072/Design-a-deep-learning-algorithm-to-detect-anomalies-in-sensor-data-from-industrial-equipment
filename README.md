# ⚙️ Industrial Equipment Anomaly Detection using Deep Learning

A Deep Learning project that detects anomalies in industrial equipment using multivariate time-series sensor data. This project implements an **LSTM Autoencoder** to learn normal operating patterns from industrial sensor readings and identify abnormal behavior based on reconstruction error. The proposed solution supports predictive maintenance by enabling early fault detection and minimizing unexpected equipment failures.

---

## 📌 Project Overview

Industrial equipment continuously generates large volumes of sensor data during operation. Detecting anomalies in this data is crucial for preventing equipment failures, reducing maintenance costs, and improving operational efficiency.

This project develops an **LSTM Autoencoder-based anomaly detection model** that learns the normal behavior of industrial machinery from historical sensor data. During inference, sequences with high reconstruction errors are identified as anomalous, enabling timely maintenance and reducing system downtime.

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

The dataset contains simulated sensor measurements collected from turbofan engines operating under different conditions until system failure. Each engine is monitored over multiple operational cycles, making it a benchmark dataset for predictive maintenance, anomaly detection, and Remaining Useful Life (RUL) estimation.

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

The anomaly detection model is based on an **LSTM Autoencoder** consisting of:

* Input Layer
* LSTM Encoder
* Repeat Vector
* LSTM Decoder
* TimeDistributed Dense Output Layer

The model is trained on normal operating sequences. During prediction, sequences with reconstruction errors exceeding a predefined threshold are classified as anomalies.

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
* Normalize sensor data
* Generate time-series sequences
* Train the LSTM Autoencoder
* Calculate reconstruction errors
* Detect anomalous operating conditions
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

## 📌 Future Enhancements

* Real-time anomaly detection using streaming sensor data
* Dynamic anomaly threshold optimization
* Explainable AI (XAI) for anomaly interpretation
* Remaining Useful Life (RUL) prediction
* Interactive Streamlit dashboard
* REST API deployment using Flask or FastAPI
* Edge deployment with TensorFlow Lite

---

## 🤝 Contributing

Contributions are welcome!

1. Fork this repository.
2. Create a feature branch.
3. Commit your changes.
4. Push the branch.
5. Open a Pull Request.

---

## 👨‍💻 Author

**Satyam Raj**
