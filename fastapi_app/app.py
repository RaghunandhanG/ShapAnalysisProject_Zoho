from time import time
from contextlib import asynccontextmanager
from typing import Union
from fastapi.responses import JSONResponse
from fastapi import FastAPI, Form, UploadFile, File
import os
import webbrowser
from utils.helper_functions import *
import joblib
import pandas as pd
import numpy as np
from fastapi.responses import HTMLResponse



@asynccontextmanager
async def lifespan(app: FastAPI):

    global shapManager

    shapManager = None
    try :

        base_path = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_path, "default_data")

        model = joblib.load(os.path.join(data_dir, "RandomForestClassifier.pkl"))
        class_names = {ind: cl for ind, cl in enumerate(model.classes_)}
        print("✅ Model loaded successfully, Class names:", class_names)

        X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"))
        X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv"))
        y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv"))
        y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv"))

        # i have the extra column index added while saving the csv, so removing that
        X_train = X_train.loc[:, X_train.columns != 'Unnamed: 0']
        X_test = X_test.loc[:, X_test.columns != 'Unnamed: 0']
        y_train = y_train.loc[:, y_train.columns != 'Unnamed: 0']
        y_test = y_test.loc[:, y_test.columns != 'Unnamed: 0']


        shapManager = ShapManager(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, model=model)
        print(shapManager)

    except Exception as e:
        print(f"Error occurred: {e}")
        raise  # Prevent server from starting with broken state

    
    print(f"Server initialized !!!")

    yield




app = FastAPI(lifespan=lifespan)


@app.get("/status")
def check_status():

    print(shapManager.model)
    return JSONResponse(content={"status": "running", "message": "FastAPI server is healthy"})


@app.post("/GetShapPlotsSingle")
def shapSingleInstance(

    index: int = Form(None),
    Source_Port : float = Form(None),
    Destination_Port: float = Form(None),
    NAT_Source_Port: float = Form(None),
    NAT_Destination_Port : float = Form(None),
    Bytes : float = Form(None),
    Bytes_Sent : float = Form(None),
    Bytes_Received : float = Form(None),
    Packets : float = Form(None),
    Elapsed_Time_sec : float = Form(None),
    pkts_sent : float = Form(None),
    pkts_received : float = Form(None)
    
):
    
    if index is not None:
        html_content = shapManager.getShapForSingleInstance(index=index, instance=None)

    else:

        """ValueError: Shape of passed values is (11, 1), indices imply (11, 11)"""

        print("No of columns in X_test:", shapManager.X_test.shape[1])
        instance = pd.DataFrame([[Source_Port, Destination_Port, NAT_Source_Port, NAT_Destination_Port, Bytes, Bytes_Sent, Bytes_Received, Packets, Elapsed_Time_sec, pkts_sent, pkts_received]], columns=shapManager.X_test.columns)
        
        html_content = shapManager.getShapForSingleInstance(index=None, instance=instance)
    
    return HTMLResponse(content=html_content, status_code=200)
    


@app.post("/GetShapPlotsMulti")
def shapSingleInstance(
    start_index : int = Form(...),
    stop_index : int = Form(...),
    Top_n : int = Form(...)
    
):

    html_content, top_feature_names = shapManager.getShapForMultipleInstances(start_index=start_index, stop_index=stop_index, Top_n=Top_n)
    
    return HTMLResponse(content=html_content, status_code=200)


@app.post("/uploadData")
async def initialize_model_and_dataset(model_file : UploadFile = File(...), X_train : UploadFile = File(...), X_test : UploadFile = File(...)):
    
    upload_folder_path = "uploads"
    model_folder_path = upload_folder_path + "/models/"
    dataset_folder_path = upload_folder_path + "/dataset/"

    if not os.path.exists(upload_folder_path):
        os.mkdir(upload_folder_path)

    if not os.path.exists(model_folder_path):
        os.mkdir(model_folder_path)

    if not os.path.exists(dataset_folder_path):
        os.mkdir(dataset_folder_path)


    model_path = model_folder_path +  model_file.filename

    X_train_dataset_path = dataset_folder_path + X_train.filename
    X_test_dataset_path = dataset_folder_path + X_test.filename

    with open(model_path, "wb") as f:
        f.write(await model_file.read())

    with open(X_train_dataset_path, "wb") as f:
        f.write(await X_train.read())

    with open(X_test_dataset_path, "wb") as f:
        f.write(await X_test.read())

    
    X_train = pd.read_csv(X_train_dataset_path)
    X_test = pd.read_csv(X_test_dataset_path)

    shapManager.model = joblib.load(model_path)
    shapManager.X_train = X_train = X_train.loc[:, X_train.columns != 'Unnamed: 0']
    shapManager.X_test = X_test = X_test.loc[:, X_test.columns != 'Unnamed: 0']
    shapManager.explainer = shap.TreeExplainer(shapManager.model, shapManager.X_train)

    html_content = """

        <!DOCTYPE html>
        <h1> Model and Dataset uploaded successfully </h1>

        """
    
    return HTMLResponse(content=html_content)