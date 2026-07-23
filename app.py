from flask import Flask, request, render_template_string
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin


# =====================================================
# Custom Transformer (must exist before joblib.load)
# =====================================================
class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X)

        self.q1_ = X.quantile(0.25)
        self.q3_ = X.quantile(0.75)

        self.iqr_ = self.q3_ - self.q1_

        self.lower_ = self.q1_ - self.factor * self.iqr_
        self.upper_ = self.q3_ + self.factor * self.iqr_

        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        X = X.clip(
            lower=self.lower_,
            upper=self.upper_,
            axis=1
        )
        return X.values


# =====================================================
# Flask App
# =====================================================

app = Flask(__name__)

# Load the saved pipeline
model = joblib.load("uber_fare_model.pkl")


HTML = """
<!DOCTYPE html>

<html>

<head>

<title>Uber Fare Prediction</title>

<style>

body{
font-family:Arial;
background:#f5f5f5;
}

.container{

width:700px;
margin:auto;
margin-top:30px;
background:white;
padding:20px;
border-radius:10px;

}

label{

display:block;
margin-top:10px;

}

input,select{

width:100%;
padding:8px;

}

button{

margin-top:20px;
width:100%;
padding:12px;
font-size:16px;

}

.result{

font-size:22px;
color:green;
margin-top:20px;

}

.error{

font-size:20px;
color:red;
margin-top:20px;

}

</style>

</head>

<body>

<div class="container">

<h1>Uber Fare Prediction</h1>

<form action="/predict" method="POST">

<label>Car Condition</label>

<select name="car_condition" required>

<option>Bad</option>
<option>Good</option>
<option>Very Good</option>
<option>Excellent</option>

</select>


<label>Weather</label>

<select name="weather" required>

<option>sunny</option>
<option>rainy</option>
<option>cloudy</option>
<option>stormy</option>
<option>windy</option>

</select>


<label>Traffic Condition</label>

<select name="traffic_condition" required>

<option>Flow Traffic</option>
<option>Dense Traffic</option>
<option>Congested Traffic</option>

</select>


<label>Pickup Longitude</label>
<input type="number" step="any" name="pickup_longitude" required>

<label>Pickup Latitude</label>
<input type="number" step="any" name="pickup_latitude" required>

<label>Dropoff Longitude</label>
<input type="number" step="any" name="dropoff_longitude" required>

<label>Dropoff Latitude</label>
<input type="number" step="any" name="dropoff_latitude" required>

<label>Passenger Count</label>
<input type="number" min="1" max="6" name="passenger_count" required>

<label>Hour</label>
<input type="number" min="0" max="23" name="hour" required>

<label>Day</label>
<input type="number" min="1" max="31" name="day" required>

<label>Month</label>
<input type="number" min="1" max="12" name="month" required>

<label>Weekday</label>
<input type="number" min="0" max="6" name="weekday" required>

<label>Year</label>
<input type="number" min="2009" max="2015" name="year" required>

<label>Distance</label>
<input type="number" step="any" name="distance" required>

<label>Bearing</label>
<input type="number" step="any" name="bearing" required>

<label>Distance to JFK</label>
<input type="number" step="any" name="jfk_dist" required>

<label>Distance to EWR</label>
<input type="number" step="any" name="ewr_dist" required>

<label>Distance to LGA</label>
<input type="number" step="any" name="lga_dist" required>

<label>Distance to Statue of Liberty</label>
<input type="number" step="any" name="sol_dist" required>

<label>Distance to NYC Center</label>
<input type="number" step="any" name="nyc_dist" required>

<button type="submit">

Predict Fare

</button>

</form>

</div>

</body>

</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_df = pd.DataFrame({

            "Car Condition": [request.form["car_condition"]],
            "Weather": [request.form["weather"]],
            "Traffic Condition": [request.form["traffic_condition"]],

            "pickup_longitude": [float(request.form["pickup_longitude"])],
            "pickup_latitude": [float(request.form["pickup_latitude"])],

            "dropoff_longitude": [float(request.form["dropoff_longitude"])],
            "dropoff_latitude": [float(request.form["dropoff_latitude"])],

            "passenger_count": [float(request.form["passenger_count"])],

            "hour": [float(request.form["hour"])],
            "day": [float(request.form["day"])],
            "month": [float(request.form["month"])],
            "weekday": [float(request.form["weekday"])],
            "year": [float(request.form["year"])],

            "jfk_dist": [float(request.form["jfk_dist"])],
            "ewr_dist": [float(request.form["ewr_dist"])],
            "lga_dist": [float(request.form["lga_dist"])],
            "sol_dist": [float(request.form["sol_dist"])],
            "nyc_dist": [float(request.form["nyc_dist"])],

            "distance": [float(request.form["distance"])],
            "bearing": [float(request.form["bearing"])]
        })

        prediction = model.predict(input_df)[0]

        return render_template_string(
            HTML +
            """
            <div class="container">
            <div class="result">
            Predicted Fare = ${{ prediction }}
            </div>
            </div>
            """,
            prediction=round(prediction, 2)
        )

    except Exception as e:

        return render_template_string(
            HTML +
            """
            <div class="container">
            <div class="error">
            {{ error }}
            </div>
            </div>
            """,
            error=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)