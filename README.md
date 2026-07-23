# Uber Fare Prediction - Flask Application

## Overview

This project deploys a machine learning regression model using Flask to predict Uber trip fares. Users can enter trip information through a web interface, and the application returns the estimated fare after applying the same preprocessing pipeline used during model training.

---

## Project Structure

```
project/
│── app.py
│── uber_fare_model.pkl
│── Data_preprocessing.ipynb
│── final_internship_data.csv
└── test.py
```

---

## Prerequisites

- Python 3.10 or later
- Flask
- pandas
- scikit-learn
- joblib

Install the required packages:

```bash
pip install flask pandas scikit-learn joblib
```

---

## Running the Application

### 1. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 2. Start the Flask application

```bash
python app.py
```

The server will start at:

```
http://127.0.0.1:5000
```

Open this address in your browser.

---

## Using the Application

1. Enter the trip information:
   - Car Condition
   - Weather
   - Traffic Condition
   - Pickup and Dropoff Coordinates
   - Passenger Count
   - Date and Time
   - Distance
   - Bearing
   - Airport and NYC distance features

2. Click **Predict Fare**.

3. The application will display the predicted Uber fare.

---

## Testing the Application

The project includes a **test.py** script so the application can be tested automatically without manually filling in the web form.

The script sends several predefined trip scenarios to the running Flask application, receives the predicted fare for each request, and prints both the input values and the returned prediction in the terminal.

This allows anyone evaluating the project to verify that:

- The Flask application is running correctly.
- The saved machine learning model is loaded successfully.
- The preprocessing pipeline is applied correctly before prediction.
- Predictions are returned successfully for multiple trip scenarios.

### Run the tests

Make sure the Flask application is already running.

Open another terminal and execute:

```bash
python test.py
```

Example output:

```
Testing Uber Fare Prediction Flask App

[1] Short City Trip
Prediction: Predicted Fare = $24.80

[2] Airport Trip
Prediction: Predicted Fare = $40.16

[3] Rush Hour Trip
Prediction: Predicted Fare = $33.50

[4] Rainy Medium Trip
Prediction: Predicted Fare = $43.99
```

The script enables the reviewer to test the deployed application independently without manually entering values through the user interface.

---

## Model

The trained machine learning pipeline is stored in:

```
uber_fare_model.pkl
```

The saved pipeline includes both the preprocessing steps and the trained regression model, ensuring that new user inputs are transformed in exactly the same way as during training before generating predictions.