This folder is optional and left empty by default.

- At runtime, the API loads the model from `app/model/heart_model.joblib`.
- During Docker builds on Render, `train_model.py` runs and ensures `app/model/heart_model.joblib` exists (fallback synthetic model when dataset is missing).
- If you prefer to keep an artifact here, you can copy the joblib into this folder, but it is ignored by `.gitignore`.
