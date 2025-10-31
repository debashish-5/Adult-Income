from flask import Flask, request, render_template_string
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
app = Flask(__name__)

# Load the trained pipeline and feature list
model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")
df = pd.read_csv('clean-Update-Adult-Income.csv')
x = df.drop('Income',axis=1)

# HTML Template (1 page, inline CSS)
html_page = """
<!DOCTYPE html>
<html>
<head>
    <title>Adult Income Prediction App</title>
    <style>
      body { font-family: Arial, sans-serif; background:#000000; margin:0; padding:20px; }
      .container {background: #000000;border-radius: 10px;padding: 30px;max-width: 600px;margin: auto;box-shadow: 0 3px 8px rgb(255 255 255 / 20%);border: 5px solid #2aff18;}
      h1 {text-align: center;background-color: red;color: white;border: 3px solid #79ef56;}
      h3{color:white;}
      input[type=text], input[type=file] { width:100%; padding:10px; margin-top:8px; border:1px solid #ccc; border-radius:5px;border: 3px solid #79ef56; }
      button { background:#1e90ff; color:white; padding:10px; border:none; width:100%; margin-top:10px; border-radius:5px; cursor:pointer; }
      button:hover { opacity:0.9; }
      .result { margin-top:20px; padding:10px; background:#e1ffe1; border:1px solid #3bb13b; border-radius:5px; }
    </style>
</head>
<body>
<div class="container">
    <h1>INCOME PREDICTOR</h1>

    <form method="POST" enctype="multipart/form-data">
      <br><br>
      <h3>2. Enter values:</h3>
      <input type="text" placeholder="Age" name="a"><br>
      <input type="text" placeholder="Workclass" name="b"><br>
      <input type="text" placeholder="Fnlwgt" name="c"><br>
      <input type="text" placeholder="Education" name="d"><br>
      <input type="text" placeholder="Education_Num" name="e"><br>
      <input type="text" placeholder="Material Status" name="f"><br>
      <input type="text" placeholder="Occuptation" name="g"><br>
      <input type="text" placeholder="Relationship" name="h"><br>
      <input type="text" placeholder="Race" name="i"><br>
      <input type="text" placeholder="Sex" name="j"><br>
      <input type="text" placeholder="Capital Gain" name="k"><br>
      <input type="text" placeholder="Capital Loss" name="l"><br>
      <input type="text" placeholder="Hours Per Week" name="m"><br>
      <input type="text" placeholder="Native Country" name="n"><br>


      <button type="submit">Predict</button>
    </form>

    {% if result %}
       <div class="result">{{ result }}</div>
    {% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":

        request.form.get("a")
        a = float(request.form["a"])
        b = request.form["b"]
        c = float(request.form["c"])
        d = request.form["d"]
        e = float(request.form["e"])
        f = request.form["f"]
        g = request.form["g"]
        h = request.form["h"]
        i = request.form["i"]
        j = request.form["j"]
        k = float(request.form["k"])
        l = float(request.form["l"])
        m = float(request.form["m"])
        n = request.form["n"]


        input_features = [[a, b, c, d, e, f, g, h,i,j,k,l,m,n]]
        columns = ['Age','Workclass','Fnlwgt','Education','Education_Num','Material_Status','Occuptation','Relationship','Race','Sex','Capital_Gain','Capital_Loss','Hours_per_Week','Native_Country']

        user_input = pd.DataFrame(input_features,columns=columns)
        final_upgrade = pipeline.transform(user_input) 
        prediction = model.predict(final_upgrade)        
        result = f"Prediction:{prediction[0]}"

    return render_template_string(html_page, result=result)


if __name__ == "__main__":
    app.run(debug=True)
