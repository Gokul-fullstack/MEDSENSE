# TumorSense - Hosting Guide

## Quick Hosting Options

### Option 1: Render.com (Recommended - Free Tier)

**Steps:**

1. **Push to GitHub** (if not already)
   ```bash
   cd '/Users/harishu/Desktop/Harish U'
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/TumorSense.git
   git branch -M main
   git push -u origin main
   ```

2. **Create Render Account**
   - Go to https://render.com
   - Sign up with GitHub

3. **Deploy on Render**
   - Click "New +" → "Web Service"
   - Connect your GitHub repository
   - Fill in details:
     - **Name:** TumorSense
     - **Environment:** Python
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `gunicorn app:app`
     - **Instance:** Free tier
   - Click "Deploy"

4. **Your app will be live at:** `https://tumorsense-xxxx.onrender.com`

---

### Option 2: Railway.app (Free Tier)

1. Go to https://railway.app
2. Sign in with GitHub
3. Click "New Project" → "Deploy from GitHub repo"
4. Select this repository
5. Railway auto-detects Flask and deploys
6. Your app will be live in minutes

---

### Option 3: PythonAnywhere (Free Tier)

1. Go to https://www.pythonanywhere.com
2. Create free account
3. Upload files via "Files" section
4. Create web app (Flask)
5. Configure to use `app:app`
6. Your app will be live at `YOUR_USERNAME.pythonanywhere.com`

---

### Option 4: Deploy Locally with Gunicorn

```bash
cd '/Users/harishu/Desktop/Harish U'
pip install gunicorn
gunicorn app:app --workers 4 --bind 0.0.0.0:8000
```

Visit: `http://localhost:8000`

---

## Project Structure for Deployment

```
TumorSense/
├── app.py
├── model.py
├── image_processing.py
├── requirements.txt
├── Procfile              (added for deployment)
├── .gitignore           (added for deployment)
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── uploads/
├── test1.jpeg
├── test2.jpeg
└── test3.jpeg
```

---

## Important Notes

- **Free tier limitations:** Render/Railway may sleep after inactivity. Use paid tier for production.
- **File uploads:** Test files are stored in `static/uploads/` directory
- **Model training:** Happens on first app load, may take 10-30 seconds initially
- **Max upload size:** Set to 5MB in `app.py`

---

## Troubleshooting

**Issue: Build fails with opencv-python**
- Solution: We use `opencv-python-headless` in requirements.txt (already done)

**Issue: Model takes too long to train**
- Solution: Normal behavior on first request. Subsequent requests are instant.

**Issue: File uploads not persisting**
- Solution: On free tiers, uploads are deleted periodically. Use cloud storage (AWS S3, etc.) for production.

---

## Local Testing Before Hosting

```bash
cd '/Users/harishu/Desktop/Harish U'
python3 app.py
```

Visit: `http://127.0.0.1:5000`

Upload test images to verify everything works.

---

**Recommended:** Use **Render.com** or **Railway.app** for easiest deployment with GitHub integration.
