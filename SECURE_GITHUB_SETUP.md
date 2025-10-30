# 🔐 Secure GitHub Setup Guide

## ⚠️ Important Security Note
GitHub no longer accepts passwords for Git operations. You need to use a **Personal Access Token (PAT)** instead.

## 🛡️ Step 1: Create a Personal Access Token

1. **Go to GitHub.com** and sign in with:
   - Email: `kiranmannkm@gmail.com`
   - Password: (your regular password)

2. **Navigate to Settings**:
   - Click your profile picture (top right)
   - Click "Settings"
   - Scroll down to "Developer settings" (left sidebar)
   - Click "Personal access tokens"
   - Click "Tokens (classic)"

3. **Generate New Token**:
   - Click "Generate new token (classic)"
   - Note: `Loan Default Prediction Repository`
   - Expiration: `90 days` (or as needed)
   - Select scopes:
     - ✅ `repo` (Full control of private repositories)
     - ✅ `workflow` (Update GitHub Action workflows)
   - Click "Generate token"

4. **⚠️ IMPORTANT**: Copy the token immediately! You won't see it again.

## 🚀 Step 2: Create Repository on GitHub

1. **New Repository**:
   - Go to [GitHub.com](https://github.com)
   - Click "+" → "New repository"
   - Repository name: `Loan_Default_Prediction_Kiran`
   - Description: `Complete ML Pipeline for Loan Default Prediction with GCP Deployment`
   - Set to Public (recommended for portfolio)
   - **Don't initialize** with README, .gitignore, or license
   - Click "Create repository"

## 🔧 Step 3: Push Your Code

After creating the repository and getting your Personal Access Token:

```bash
# Add remote repository
git remote add origin https://github.com/KiranMann/Loan_Default_Prediction_Kiran.git

# Push to GitHub (you'll be prompted for credentials)
git branch -M main
git push -u origin main
```

**When prompted for credentials:**
- Username: `KiranMann` (or your GitHub username)
- Password: `[paste your Personal Access Token here]`

## 💡 Alternative: Use GitHub CLI (Recommended)

Install GitHub CLI for easier authentication:
```bash
# Install GitHub CLI (if you have Homebrew)
brew install gh

# Authenticate
gh auth login

# Create and push repository in one command
gh repo create Loan_Default_Prediction_Kiran --public --push --source .
```

## 🔒 Security Best Practices

1. **Never commit passwords or tokens to your repository**
2. **Use environment variables for sensitive data**
3. **Enable two-factor authentication on GitHub**
4. **Regularly rotate your Personal Access Tokens**
5. **Use SSH keys for long-term authentication**

## 📱 Quick Setup Commands

Once you have your Personal Access Token:
```bash
cd /Users/kiranmann/Downloads/Loan_Default_Prediction_Kiran
git remote add origin https://github.com/KiranMann/Loan_Default_Prediction_Kiran.git
git branch -M main
git push -u origin main
```

Your repository will be live at:
**https://github.com/KiranMann/Loan_Default_Prediction_Kiran**