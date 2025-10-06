import numpy as np
from flask import Flask, render_template, request
import math
import pickle

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model2 = pickle.load(open('model.pkl','rb'))

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from the form
        int_features = [float(i) for i in request.form.values()]
        final_features = np.array(int_features).reshape(1, -1)

        # Make prediction
        prediction = model2.predict(final_features)
        output = round(prediction[0], 2)

        return render_template('index.html', predict_text=f"Number of weekly rides: {math.floor(output)}")
    except Exception as e:
        return render_template('index.html', predict_text=f"Error: {e}")

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)
