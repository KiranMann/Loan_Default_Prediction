#!/bin/bash

# GitHub Repository Push Commands
# Run these commands after creating the repository on GitHub.com

echo "Setting up remote repository..."

# Add the remote repository
git remote add origin https://github.com/KiranMann/Loan_Default_Prediction_Kiran.git

# Set the main branch
git branch -M main

# Push to GitHub
git push -u origin main

echo "Repository successfully pushed to GitHub!"
echo "Your repository will be available at: https://github.com/KiranMann/Loan_Default_Prediction_Kiran"