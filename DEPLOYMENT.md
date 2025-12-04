# Deployment Guide for Streamlit Community Cloud

## Step 1: Push Code to GitHub

1. **Initialize Git** (if not already done):
   ```bash
   git init
   ```

2. **Add your GitHub remote** (replace with your repository URL):
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   ```

3. **Add all files**:
   ```bash
   git add .
   ```

4. **Commit**:
   ```bash
   git commit -m "Initial commit: Excel Risk Visualization Tool"
   ```

5. **Push to GitHub**:
   ```bash
   git branch -M main
   git push -u origin main
   ```

## Step 2: Deploy to Streamlit Community Cloud

1. **Go to Streamlit Community Cloud**: https://share.streamlit.io/

2. **Sign in** with your GitHub account

3. **Click "New app"**

4. **Select your repository** from the dropdown

5. **Configure the app**:
   - **Main file path**: `app.py`
   - **Python version**: 3.9 or 3.10 (recommended)

6. **Add Secrets** (for OpenAI API key):
   - Click "Advanced settings"
   - Go to "Secrets" tab
   - Add:
     ```
     OPENAI_API_KEY=your_api_key_here
     ```

7. **Click "Deploy"**

8. **Wait for deployment** (usually 2-5 minutes)

9. **Your app will be live at**: `https://YOUR_APP_NAME.streamlit.app`

## Important Notes

- Make sure your `.env` file is in `.gitignore` (already done)
- The OpenAI API key should be added as a Streamlit secret, NOT in the code
- The app will automatically use the secret as an environment variable

