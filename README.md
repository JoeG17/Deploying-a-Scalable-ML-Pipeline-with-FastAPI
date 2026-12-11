# Deploying a Scalable ML Pipeline with FastAPI

GitHub repository: https://github.com/JoeG17/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

This project trains a Random Forest classifier on the UCI Census Income data to predict whether a person earns more than $50K, and serves it with a FastAPI REST API. See `model_card.md` for model details and `slice_output.txt` for performance on data slices.

## How to run

```
conda env create -f environment.yml
conda activate fastapi
python train_model.py          # trains and saves model/model.pkl and model/encoder.pkl, writes slice_output.txt
pytest test_ml.py -v           # runs the unit tests
flake8 .                       # lint
uvicorn main:app --reload      # starts the API on http://127.0.0.1:8000
python local_api.py            # in a second terminal: sends a GET and a POST to the API
```

---

Working in a command line environment is recommended for ease of use with git and dvc. If on Windows, WSL1 or 2 is recommended.

# Environment Set up (pip or conda)
* Option 1: use the supplied file `environment.yml` to create a new environment with conda
* Option 2: use the supplied file `requirements.txt` to create a new environment with pip
    
## Repositories
* Create a directory for the project and initialize git.
    * As you work on the code, continually commit changes. Trained models you want to use in production must be committed to GitHub.
* Connect your local git repo to GitHub.
* Setup GitHub Actions on your repo. You can use one of the pre-made GitHub Actions if at a minimum it runs pytest and flake8 on push and requires both to pass without error.
    * Make sure you set up the GitHub Action to have the same version of Python as you used in development.

# Data
* Download census.csv and commit it to dvc.
* This data is messy, try to open it in pandas and see what you get.
* To clean it, use your favorite text editor to remove all spaces.

# Model
* Using the starter code, write a machine learning model that trains on the clean data and saves the model. Complete any function that has been started.
* Write unit tests for at least 3 functions in the model code.
* Write a function that outputs the performance of the model on slices of the data.
    * Suggestion: for simplicity, the function can just output the performance on slices of just the categorical features.
* Write a model card using the provided template.

# API Creation
*  Create a RESTful API using FastAPI this must implement:
    * GET on the root giving a welcome message.
    * POST that does model inference.
