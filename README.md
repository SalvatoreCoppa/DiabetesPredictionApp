# Diabetes Prediction App [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)]()
Streamlit Web App to predict the onset of diabetes based on diagnostic measures. 

## Summary
This repository acts as a guide for using Streamlit to build machine learning applications quickly. 
Here we use a real-world example of predicting if a patient has diabetes and build a machine learning model.
The model uses an Artificial Neural Network (ANN) and a Random Forest (RF) model.
The data are pre-processed and the model is trained using pipelines to automate the tuning of the machine learning model's hyperparameters and then evaluated.
The final model is then saved and used for inference on new data.
A Streamlit App was then built using the saved model to make predictions on new data. 
Finally, the Web App is deployed on Docker.

## Data

The data for the following example is originally from the [National Institute of Diabetes and Digestive and Kidney Diseases](https://www.niddk.nih.gov/) and is [available on Kaggle.](https://www.kaggle.com/uciml/pima-indians-diabetes-database) The data contains information on females at least 21 years old of Pima Indian heritage.
Since the data has been added to the `data/` directory, cloning this repository would suffice.

## Files
- `diabetes_prediction_ann.ipynb` : Jupyter Notebook with all the workings including pre-processing, modelling and inference with an ANN.
- `diabetes_prediction_rf.ipynb` : Jupyter Notebook with all the workings including pre-processing, modelling and inference a RF.
- `diabetes_prediction_rf_pipeline.ipynb` : Jupyter Notebook with all the workings including pre-processing, pipelined modelling with a GridSearch and inference a RF.
- `app.py` : Streamlit App script
- `app_pipeline.py` : Streamlit App script for pipelined modelling
- `requirements.txt` : pre-requisites libraries for the project
- `models/` : trained model files and scaler objects
- `data/` : source data
- `logs/` : logs for the application

## Pre-requisites

The project was developed using python 3.6.7 with the following packages.
- Pandas
- Numpy
- Scikit-learn
- Pandas-profiling
- Joblib
- Streamlit

Installation with pip:

```bash
pip install -r requirements.txt
```

## Getting Started
Once the pre-requisites are installed, you can run one of the Jupyter Notebooks in the `notebooks/` directory to train the model. 
Once you run the notebook, the model is saved in the `models/` directory, along with the scaler object
for the notebooks *diabetes_prediction_ann.ipynb* and *diabetes_prediction_rf.ipynb* and the tranformer object for
the notebook *diabetes_prediction_rf_pipeline.ipynb*.

Depending on the notebook you have used, you can run the corresponding Streamlit App in your local machine.
Open the terminal in your machine and run the following command to access the web application in your localhost.

```bash
streamlit run app.py
```
or
```bash
streamlit run app_pipeline.py
```    

The application will be available at `localhost:8501` on your browser.

## Run the Diabetes Prediction App on Docker
Alternatively you can build the Docker container and access the application at `localhost:8501` on your browser.

### Install Docker Desktop on Ubuntu

To install Docker Desktop successfully, you must meet the system requirements.

* Have a 64-bit version of either Ubuntu Lunar Lobster 23.04 or Ubuntu Jammy Jellyfish 22.04 (LTS) 
* 64-bit kernel and CPU support for virtualization.
* KVM virtualization support. Follow the KVM virtualization support instructions to check if the KVM kernel modules are 
enabled and how to provide access to the KVM device.  
* QEMU must be version 5.2 or later. We recommend upgrading to the latest version.
* At least 4 GB of RAM.

Refer to [Install Docker Desktop on Linux](https://docs.docker.com/desktop/install/linux-install/#system-requirements)

Docker Desktop is supported on x86_64 (or amd64) architecture.
For non-Gnome Desktop environments, gnome-terminal must be installed:

### Deploy the Diabetes Prediction App on Docker

The first step is to build the Docker image and run the container.
This can be done by creating a Dockerfile in the project directory:

```Dockerfile
FROM python:3.13-slim

WORKDIR /app

# Copy requirements
COPY requirements.txt ./requirements.txt

# Install dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libxrender1 \
    gcc \
    g++ \
    build-essential \
RUN pip install --upgrade pip
RUN pip3 install -r requirements.txt

# Expose port
EXPOSE 8501

ADD data /app/data
COPY app_pipeline.py /app
# COPY app.py /app
ADD models /app/models
ADD logs /app/logs

# Create an entry point to make the image executable
ENTRYPOINT ["streamlit", "run"]
# Run the application:
CMD ["app_pipeline.py"]
```
and then running the following commands:

```bash
# Build the Docker image
docker build --tag diabetes .
# Run the Docker container
docker run --publish 8501:8501 -it diabetes
```
You can access the application at `localhost:8501` on your browser.
Moroever, you can view the image just crated by running the following command:
```bash
docker images
```
or you can view the running containers and get the container id by running the following command:
```bash
docker ps
```

Finally, you can check the vulnerability of the image in Docker Desktop:
'![Screenshot 2024-11-27 at 18.42.11.png](imgs/vulnerabilities.png)
and click on *Start Analysis* to view the vulnerabilities.

To access the container, open a new terminal and run the following command:

### Access to the container
To access the container, open a new terminal and run the following command:

```bash
docker exec -it <container_id> /bin/bash
```

## Saving the Image on Docker Hub

Register on Docker Hub and create a repository. 
Then run the following commands to save the Docker image on Docker Hub.

```bash
docker login -u "username" docker.io
docker tag diabetes <username>/diabetes
docker push docker.io/<username>/diabetes
```

## Acknowledgements

[Kaggle](https://kaggle.com/), for providing the data for the machine learning pipeline.  
[Streamlit](https://www.streamlit.io/), for the open-source library for rapid prototyping.



