import requests
from bs4 import BeautifulSoup

URL = "http://127.0.0.1:5000/predict"

test_cases = [

    {
        "name": "Short City Trip",
        "data": {
            "car_condition":"Good",
            "weather":"sunny",
            "traffic_condition":"Flow Traffic",
            "pickup_longitude":-73.9855,
            "pickup_latitude":40.7580,
            "dropoff_longitude":-73.9810,
            "dropoff_latitude":40.7610,
            "passenger_count":1,
            "hour":10,
            "day":15,
            "month":6,
            "weekday":2,
            "year":2013,
            "distance":2.1,
            "bearing":45,
            "jfk_dist":22,
            "ewr_dist":18,
            "lga_dist":10,
            "sol_dist":9,
            "nyc_dist":1
        }
    },

    {
        "name": "Airport Trip",
        "data": {
            "car_condition":"Excellent",
            "weather":"sunny",
            "traffic_condition":"Flow Traffic",
            "pickup_longitude":-73.9855,
            "pickup_latitude":40.7580,
            "dropoff_longitude":-73.7781,
            "dropoff_latitude":40.6413,
            "passenger_count":2,
            "hour":11,
            "day":8,
            "month":4,
            "weekday":3,
            "year":2014,
            "distance":21,
            "bearing":125,
            "jfk_dist":0,
            "ewr_dist":34,
            "lga_dist":12,
            "sol_dist":27,
            "nyc_dist":20
        }
    },

    {
        "name": "Rush Hour Trip",
        "data": {
            "car_condition":"Good",
            "weather":"cloudy",
            "traffic_condition":"Congested Traffic",
            "pickup_longitude":-73.9855,
            "pickup_latitude":40.7580,
            "dropoff_longitude":-73.9500,
            "dropoff_latitude":40.7700,
            "passenger_count":1,
            "hour":18,
            "day":21,
            "month":9,
            "weekday":5,
            "year":2012,
            "distance":7,
            "bearing":60,
            "jfk_dist":18,
            "ewr_dist":22,
            "lga_dist":9,
            "sol_dist":10,
            "nyc_dist":4
        }
    },

    {
        "name": "Rainy Medium Trip",
        "data": {
            "car_condition":"Very Good",
            "weather":"rainy",
            "traffic_condition":"Dense Traffic",
            "pickup_longitude":-73.9900,
            "pickup_latitude":40.7500,
            "dropoff_longitude":-73.9500,
            "dropoff_latitude":40.7600,
            "passenger_count":3,
            "hour":19,
            "day":5,
            "month":11,
            "weekday":1,
            "year":2015,
            "distance":8,
            "bearing":50,
            "jfk_dist":19,
            "ewr_dist":25,
            "lga_dist":11,
            "sol_dist":12,
            "nyc_dist":3
        }
    }
]

print("=" * 80)
print("Testing Uber Fare Prediction Flask App")
print("=" * 80)

for i, tc in enumerate(test_cases, start=1):

    print(f"\\n[{i}] {tc['name']}")
    print("-" * 80)

    # Print important input values
    d = tc["data"]
    print(f"Car Condition : {d['car_condition']}")
    print(f"Weather       : {d['weather']}")
    print(f"Traffic       : {d['traffic_condition']}")
    print(f"Passengers    : {d['passenger_count']}")
    print(f"Date/Time     : {d['day']}/{d['month']}/{d['year']}  Hour {d['hour']}")
    print(f"Distance      : {d['distance']}")
    print(f"Bearing       : {d['bearing']}")
    print(f"Pickup        : ({d['pickup_latitude']}, {d['pickup_longitude']})")
    print(f"Dropoff       : ({d['dropoff_latitude']}, {d['dropoff_longitude']})")

    # Send request
    response = requests.post(URL, data=d)

    if response.status_code != 200:
        print(f"Request Failed (HTTP {response.status_code})")
        continue

    # Extract prediction from HTML
    soup = BeautifulSoup(response.text, "html.parser")
    text = soup.get_text(separator=" ", strip=True)

    if "Predicted Fare" in text:
        start = text.find("Predicted Fare")
        prediction = text[start:start+40]
        print(f"Prediction    : {prediction}")
    else:
        print("Prediction not found in response")

print("\\n" + "=" * 80)
print("All model test cases executed.")
print("=" * 80)