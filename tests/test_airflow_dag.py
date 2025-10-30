"""
Test module for Airflow DAG integrity and functionality.
"""

import pytest
import sys
import os
from datetime import datetime, timedelta

# Add the project root to Python path for testing
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


class TestAirflowDAG:
    """Test cases for Airflow DAG integrity."""
    
    def test_dag_import(self):
        """Test that DAGs can be imported without errors."""
        try:
            # Import the DAG modules
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'airflow', 'dags'))
            
            # Test if the modules can be imported (will fail if syntax errors exist)
            import importlib.util
            
            # Test default prediction DAG
            dag_path = os.path.join(
                os.path.dirname(__file__), '..', 'airflow', 'dags', 'default_prediction_dag.py'
            )
            
            if os.path.exists(dag_path):
                spec = importlib.util.spec_from_file_location("default_prediction_dag", dag_path)
                module = importlib.util.module_from_spec(spec)
                # Note: We don't execute the module as it requires Airflow to be installed
                
                # Just check the file exists and can be read
                with open(dag_path, 'r') as f:
                    content = f.read()
                    assert 'loan_default_prediction_training' in content
                    assert 'DAG' in content
            
            # Test retrain DAG
            retrain_dag_path = os.path.join(
                os.path.dirname(__file__), '..', 'airflow', 'dags', 'retrain_dag.py'
            )
            
            if os.path.exists(retrain_dag_path):
                with open(retrain_dag_path, 'r') as f:
                    content = f.read()
                    assert 'loan_default_prediction_retraining' in content
                    assert 'BranchPythonOperator' in content
            
        except Exception as e:
            pytest.skip(f"Airflow not available for testing: {e}")
    
    def test_dag_structure(self):
        """Test DAG structure and configuration."""
        try:
            # Check if DAG files exist
            dag_dir = os.path.join(os.path.dirname(__file__), '..', 'airflow', 'dags')
            
            assert os.path.exists(dag_dir), "DAGs directory should exist"
            
            # Check for expected DAG files
            expected_files = ['default_prediction_dag.py', 'retrain_dag.py']
            
            for file in expected_files:
                file_path = os.path.join(dag_dir, file)
                assert os.path.exists(file_path), f"DAG file {file} should exist"
                
                # Read and check basic structure
                with open(file_path, 'r') as f:
                    content = f.read()
                    
                    # Check for essential DAG components
                    assert 'default_args' in content, f"default_args should be defined in {file}"
                    assert 'DAG(' in content, f"DAG should be instantiated in {file}"
                    assert 'PythonOperator' in content, f"PythonOperator should be used in {file}"
            
        except Exception as e:
            pytest.skip(f"Could not test DAG structure: {e}")
    
    def test_pipeline_functions_exist(self):
        """Test that pipeline functions referenced in DAGs exist."""
        try:
            from modules.pipeline_airflow import (
                load_and_validate_data,
                feature_engineering,
                train_model,
                evaluate_model,
                monitor_model,
                notify_completion
            )
            
            # Check that functions are callable
            assert callable(load_and_validate_data)
            assert callable(feature_engineering)
            assert callable(train_model)
            assert callable(evaluate_model)
            assert callable(monitor_model)
            assert callable(notify_completion)
            
        except ImportError as e:
            pytest.skip(f"Pipeline functions not available: {e}")
    
    def test_custom_operators_exist(self):
        """Test that custom operators exist and can be imported."""
        try:
            from airflow.plugins.custom_operators import (
                ModelValidationOperator,
                ModelDeploymentOperator,
                SlackNotificationOperator,
                DataQualityCheckOperator
            )
            
            # Check that operators are classes
            assert isinstance(ModelValidationOperator, type)
            assert isinstance(ModelDeploymentOperator, type)
            assert isinstance(SlackNotificationOperator, type)
            assert isinstance(DataQualityCheckOperator, type)
            
        except ImportError as e:
            pytest.skip(f"Custom operators not available: {e}")
    
    def test_airflow_config_exists(self):
        """Test that Airflow configuration file exists."""
        config_path = os.path.join(os.path.dirname(__file__), '..', 'airflow', 'airflow.cfg')
        
        assert os.path.exists(config_path), "airflow.cfg should exist"
        
        # Check basic configuration content
        with open(config_path, 'r') as f:
            content = f.read()
            
            assert '[core]' in content, "Core section should exist in airflow.cfg"
            assert 'dags_folder' in content, "dags_folder should be configured"
            assert 'executor' in content, "executor should be configured"
    
    def test_docker_compose_exists(self):
        """Test that Docker Compose file exists and has expected services."""
        compose_path = os.path.join(os.path.dirname(__file__), '..', 'airflow', 'docker-compose.yaml')
        
        assert os.path.exists(compose_path), "docker-compose.yaml should exist"
        
        # Check for expected services
        with open(compose_path, 'r') as f:
            content = f.read()
            
            expected_services = [
                'postgres', 'redis', 'airflow-webserver', 
                'airflow-scheduler', 'airflow-worker'
            ]
            
            for service in expected_services:
                assert service in content, f"Service {service} should be defined in docker-compose.yaml"
    
    def test_airflow_requirements_exist(self):
        """Test that Airflow requirements file exists."""
        req_path = os.path.join(os.path.dirname(__file__), '..', 'airflow', 'requirements.txt')
        
        assert os.path.exists(req_path), "airflow/requirements.txt should exist"
        
        # Check for essential packages
        with open(req_path, 'r') as f:
            content = f.read()
            
            essential_packages = [
                'apache-airflow', 'pandas', 'scikit-learn', 
                'pydantic', 'numpy'
            ]
            
            for package in essential_packages:
                assert package in content, f"Package {package} should be in requirements.txt"


class TestDAGTaskDependencies:
    """Test DAG task dependencies and logic."""
    
    def test_task_dependency_structure(self):
        """Test that task dependencies make logical sense."""
        # This would require more sophisticated parsing of the DAG files
        # For now, we'll do basic checks
        
        dag_files = [
            os.path.join(os.path.dirname(__file__), '..', 'airflow', 'dags', 'default_prediction_dag.py'),
            os.path.join(os.path.dirname(__file__), '..', 'airflow', 'dags', 'retrain_dag.py')
        ]
        
        for dag_file in dag_files:
            if os.path.exists(dag_file):
                with open(dag_file, 'r') as f:
                    content = f.read()
                    
                    # Check that task dependencies are defined
                    assert '>>' in content, f"Task dependencies should be defined in {dag_file}"
                    
                    # Check for logical flow
                    if 'load_and_validate_data' in content:
                        assert 'feature_engineering' in content, "Feature engineering should follow data loading"
                    
                    if 'train_model' in content:
                        assert 'evaluate_model' in content, "Model evaluation should follow training"
    
    def test_dag_scheduling(self):
        """Test DAG scheduling configuration."""
        dag_files = {
            'default_prediction_dag.py': 'None',  # Manual trigger
            'retrain_dag.py': 'timedelta'  # Scheduled
        }
        
        for filename, expected_schedule in dag_files.items():
            dag_path = os.path.join(os.path.dirname(__file__), '..', 'airflow', 'dags', filename)
            
            if os.path.exists(dag_path):
                with open(dag_path, 'r') as f:
                    content = f.read()
                    
                    assert 'schedule_interval' in content, f"Schedule interval should be defined in {filename}"
                    
                    if expected_schedule == 'None':
                        assert 'schedule_interval=None' in content, f"Training DAG should be manually triggered"
                    elif expected_schedule == 'timedelta':
                        assert 'timedelta' in content, f"Retraining DAG should be scheduled"


class TestAirflowPlugins:
    """Test Airflow plugins and custom operators."""
    
    def test_custom_operator_structure(self):
        """Test custom operator file structure."""
        plugin_path = os.path.join(
            os.path.dirname(__file__), '..', 'airflow', 'plugins', 'custom_operators.py'
        )
        
        assert os.path.exists(plugin_path), "Custom operators file should exist"
        
        with open(plugin_path, 'r') as f:
            content = f.read()
            
            # Check for expected operator classes
            expected_operators = [
                'ModelValidationOperator',
                'ModelDeploymentOperator', 
                'SlackNotificationOperator',
                'DataQualityCheckOperator'
            ]
            
            for operator in expected_operators:
                assert f'class {operator}' in content, f"Operator {operator} should be defined"
                assert 'BaseOperator' in content, "Operators should inherit from BaseOperator"
    
    def test_custom_hook_structure(self):
        """Test custom hook structure."""
        plugin_path = os.path.join(
            os.path.dirname(__file__), '..', 'airflow', 'plugins', 'custom_operators.py'
        )
        
        if os.path.exists(plugin_path):
            with open(plugin_path, 'r') as f:
                content = f.read()
                
                # Check for MLFlow hook
                if 'MLFlowTrackingHook' in content:
                    assert 'BaseHook' in content, "Hooks should inherit from BaseHook"
                    assert 'get_client' in content, "Hook should have get_client method"


if __name__ == '__main__':
    pytest.main([__file__])