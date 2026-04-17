# Diabetic Vision Shield - Diabetic Retinopathy Detection

This project provides:
- A FastAPI backend for diabetic retinopathy prediction
- A Streamlit frontend for interactive image upload and results visualization

## Project Structure

- `app/main.py` -> FastAPI backend
- `app/app_streamlit.py` -> Streamlit frontend
- `models/` -> Trained model files
- `requirements.txt` -> Python dependencies

## Prerequisites

- Windows
- Python environment already created at `dr_env`

## Install Dependencies

From the project root:

```powershell
cd "C:\Users\ateeq\Desktop\Diabetic Retinopathy"
dr_env\Scripts\activate
pip install -r requirements.txt
```

## Run the Application

Open two terminals.

### Terminal 1 (Backend)

```powershell
cd "C:\Users\ateeq\Desktop\Diabetic Retinopathy"
dr_env\Scripts\activate
cd app
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend URLs:
- API base: http://localhost:8000
- Swagger docs: http://localhost:8000/docs

### Terminal 2 (Frontend)

```powershell
cd "C:\Users\ateeq\Desktop\Diabetic Retinopathy"
dr_env\Scripts\activate
cd app
python -m streamlit run app_streamlit.py
```

Frontend URL:
- Streamlit app: http://localhost:8501

## Notes

- Keep backend running before starting predictions from the Streamlit app.
- If Streamlit cannot connect, verify backend is running on port 8000.
- If packages are missing, run `pip install -r requirements.txt` inside the activated environment.
