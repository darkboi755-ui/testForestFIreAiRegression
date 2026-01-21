from flask import Flask,request,jsonify, render_template
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


application = Flask(__name__)
app=application

ridge = pickle.load(open('models/ridge.pkl','rb'))

scaler = pickle.load(open('models/scaler.pkl','rb'))





@app.route("/") ## home page route
def index():
    return render_template("index.html")## render template it will just look for the folder templates and it will look for the index.html



@app.route("/predictdata",methods=['GET','POST'])
#get retreving the data , post sending the data
def predict_datapoint():
    if request.method=='POST':
        Temperature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        Ws=float(request.form.get('Ws'))
        Rain=float(request.form.get('Rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        Classes=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))

        input_scaled = scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]]); ## wrapped in [[]] because it is a 2D array and scaler expect it
        result = ridge.predict(input_scaled) #result = [42.7]  # shape (1,) that's why we do result[0] to extract the first and only value

        return render_template('home.html',result=result[0])
    else :
        return render_template('home.html')

if __name__ == "__main__":
    app.run(host='0.0.0.0')






