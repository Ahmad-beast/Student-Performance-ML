from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and encoders
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
target_encoder = pickle.load(open("target_encoder.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = []
        for col in features:
            val = request.form.get(col)
            if col in encoders:
                try:
                    encoded_val = encoders[col].transform([val])[0]
                except:
                    encoded_val = 0
                input_data.append(encoded_val)
            else:
                input_data.append(float(val))

        # Get Prediction and Probability
        prediction = model.predict([input_data])[0]
        probabilities = model.predict_proba([input_data])[0]
        
        # Get Pass index (usually 'Yes' is 1, 'No' is 0)
        # We find which index corresponds to 'Yes'
        pass_index = list(target_encoder.classes_).index('Yes')
        pass_percentage = probabilities[pass_index] * 100
        
        final_status = "PASSED" if pass_percentage >= 50 else "FAILED"
        
        # Simple Reason Logic based on common factors
        reason = ""
        if pass_percentage < 50:
            reason = "The low score is likely due to insufficient study hours or low attendance rate."
        else:
            reason = "Consistent study habits and good attendance have contributed to this positive prediction."

        result_html = f"""
            <div style='font-size: 22px; font-weight: bold; color: {'#00ff99' if final_status == 'PASSED' else '#ff4d4d'};'>
                Result: {final_status}
            </div>
            <div style='margin-top: 10px; font-size: 16px;'>
                Probability: {pass_percentage:.2f}% chance of passing.
            </div>
            <div style='margin-top: 5px; font-size: 14px; font-style: italic; opacity: 0.8;'>
                Reason: {reason}
            </div>
        """
        
        return render_template("index.html", features=features, result=result_html, success=True)
    except Exception as e:
        return render_template("index.html", features=features, result=f"Error: {str(e)}", success=False)

if __name__ == "__main__":
    app.run(debug=True)