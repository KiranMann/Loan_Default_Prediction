#!/usr/bin/env python3
"""
Web API wrapper for Loan Default Prediction Pipeline
Provides REST API endpoints to run the ML pipeline
"""

from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import JSONResponse
import uvicorn
import os
import asyncio
import subprocess
import json
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Loan Default Prediction API",
    description="REST API for running loan default prediction ML pipeline",
    version="1.0.0"
)

# Global status tracking
pipeline_status = {
    "status": "idle",
    "last_run": None,
    "result": None,
    "logs": []
}

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Loan Default Prediction Pipeline API",
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "pipeline_status": pipeline_status["status"],
        "last_run": pipeline_status["last_run"],
        "timestamp": datetime.now().isoformat()
    }

@app.post("/run-pipeline")
async def run_pipeline(background_tasks: BackgroundTasks):
    """Trigger the ML pipeline execution"""
    if pipeline_status["status"] == "running":
        return JSONResponse(
            status_code=409,
            content={"message": "Pipeline is already running", "status": "running"}
        )
    
    # Start pipeline in background
    background_tasks.add_task(execute_pipeline)
    
    return {
        "message": "Pipeline execution started",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/status")
async def get_pipeline_status():
    """Get current pipeline status"""
    return {
        "status": pipeline_status["status"],
        "last_run": pipeline_status["last_run"],
        "result": pipeline_status["result"],
        "logs": pipeline_status["logs"][-10:] if pipeline_status["logs"] else []  # Last 10 log entries
    }

@app.get("/results")
async def get_results():
    """Get the latest pipeline results"""
    if pipeline_status["result"]:
        return pipeline_status["result"]
    else:
        return JSONResponse(
            status_code=404,
            content={"message": "No results available", "status": pipeline_status["status"]}
        )

async def execute_pipeline():
    """Execute the ML pipeline"""
    try:
        pipeline_status["status"] = "running"
        pipeline_status["logs"].append(f"Pipeline started at {datetime.now().isoformat()}")
        
        # Run the pipeline
        logger.info("Starting loan default prediction pipeline...")
        result = subprocess.run(
            ["python", "LoanDefaultPrediction_pipeline.py"],
            cwd="/app",
            capture_output=True,
            text=True,
            timeout=3000  # 50 minutes timeout
        )
        
        if result.returncode == 0:
            pipeline_status["status"] = "completed"
            pipeline_status["last_run"] = datetime.now().isoformat()
            pipeline_status["result"] = {
                "success": True,
                "stdout": result.stdout,
                "execution_time": datetime.now().isoformat(),
                "message": "Pipeline completed successfully"
            }
            pipeline_status["logs"].append(f"Pipeline completed successfully at {datetime.now().isoformat()}")
            logger.info("Pipeline completed successfully")
        else:
            pipeline_status["status"] = "failed"
            pipeline_status["result"] = {
                "success": False,
                "stderr": result.stderr,
                "stdout": result.stdout,
                "return_code": result.returncode,
                "execution_time": datetime.now().isoformat()
            }
            pipeline_status["logs"].append(f"Pipeline failed at {datetime.now().isoformat()}: {result.stderr}")
            logger.error(f"Pipeline failed: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        pipeline_status["status"] = "timeout"
        pipeline_status["result"] = {
            "success": False,
            "message": "Pipeline execution timed out",
            "execution_time": datetime.now().isoformat()
        }
        pipeline_status["logs"].append(f"Pipeline timed out at {datetime.now().isoformat()}")
        logger.error("Pipeline execution timed out")
        
    except Exception as e:
        pipeline_status["status"] = "error"
        pipeline_status["result"] = {
            "success": False,
            "error": str(e),
            "execution_time": datetime.now().isoformat()
        }
        pipeline_status["logs"].append(f"Pipeline error at {datetime.now().isoformat()}: {str(e)}")
        logger.error(f"Pipeline error: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)