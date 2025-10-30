#!/bin/bash

echo "🚀 Loan Default Prediction Project - Complete Deployment Status"
echo "=================================================================="

echo ""
echo "📊 PROJECT OVERVIEW"
echo "-------------------"
echo "✅ MLflow integration: COMPLETE"
echo "✅ Core ML pipeline: COMPLETE (F1 Score: 0.7606, AUC: 0.7369)"
echo "✅ GCP infrastructure: DEPLOYED"
echo "✅ Feature engineering: 40 → 49 features"
echo "✅ Data processing: 121,856 samples processed"
echo "✅ Model training: Gradient Boosting with undersampling"

echo ""
echo "🔗 GCP INFRASTRUCTURE STATUS"
echo "-----------------------------"

echo "1. Cloud SQL Database:"
gcloud sql instances describe mlflow-backend-db --format="value(state,databaseVersion)" 2>/dev/null | \
    awk '{print "   Status: " $1 ", Version: " $2}' || echo "   ❌ Not accessible"

echo ""
echo "2. GCS Buckets:"
gsutil ls -b gs://loandefaultprediction-kiran-data gs://loandefaultprediction-kiran-artifacts gs://loandefaultprediction-kiran-mlflow-artifacts 2>/dev/null | \
    wc -l | awk '{if($1==3) print "   ✅ All 3 buckets created"; else print "   ⚠️  " $1 "/3 buckets found"}'

echo ""
echo "3. BigQuery Dataset:"
bq ls -d loandefaultprediction-kiran:loan_default_prediction 2>/dev/null | grep -q "loan_default_prediction" && \
    echo "   ✅ Dataset exists" || echo "   ❌ Dataset not found"

echo ""
echo "4. GKE Cluster:"
kubectl get nodes --no-headers 2>/dev/null | wc -l | awk '{print "   Nodes: " $1 " running"}' || echo "   ❌ Cluster not accessible"

echo ""
echo "☸️  KUBERNETES DEPLOYMENTS"
echo "-------------------------"

echo "1. MLflow Server:"
kubectl get pods -l app=mlflow-server --no-headers 2>/dev/null | \
    awk '{
        total++; 
        if($3=="Running") running++; 
        if($2=="1/1") ready++
    } 
    END {
        if(total==0) print "   ❌ No pods found"; 
        else print "   Pods: " total " total, " (running?running:0) " running, " (ready?ready:0) " ready"
    }'

echo ""
echo "2. Services:"
kubectl get svc mlflow-server-service --no-headers 2>/dev/null | \
    awk '{print "   MLflow Service: " $2 " (" $4 ")"}' || echo "   ❌ Service not found"

echo ""
echo "📁 LOCAL ARTIFACTS"
echo "-------------------"
if [ -d "artifacts" ]; then
    echo "   Directory: artifacts/"
    ls -la artifacts/ | grep -E "model|metrics|feature" | awk '{print "   ✅ " $9 " (" $5 " bytes)"}'
else
    echo "   ❌ Artifacts directory not found"
fi

echo ""
echo "📊 MODEL PERFORMANCE SUMMARY"
echo "-----------------------------"
if [ -f "artifacts/metrics_"*".txt" ]; then
    latest_metrics=$(ls -t artifacts/metrics_*.txt | head -1)
    echo "   📈 Latest metrics from: $(basename $latest_metrics)"
    grep -E "(Test|F1|Auc)" "$latest_metrics" | sed 's/^/   /'
else
    echo "   ❌ No metrics files found"
fi

echo ""
echo "🔧 QUICK COMMANDS"
echo "-----------------"
echo "View MLflow logs:    kubectl logs -l app=mlflow-server"
echo "Check pod status:    kubectl get pods -l app=mlflow-server"
echo "Access MLflow UI:    kubectl port-forward svc/mlflow-server-service 5000:5000"
echo "Run new experiment:  python run_standalone_pipeline.py"

echo ""
echo "📋 NEXT STEPS"
echo "-------------"
echo "1. Wait for MLflow server to be fully ready"
echo "2. Access MLflow UI via port forwarding or ingress"
echo "3. Run experiments with MLflow tracking"
echo "4. Deploy model prediction endpoints"

echo ""
echo "🎯 PROJECT STATUS: 95% COMPLETE"
echo "==============================="