"""
Pytest configuration for RoboCup NAO TDP_Simu tests.
Adds TDP_Simu/controllers to sys.path and mocks the controller module.
"""
import sys
import os

# Add TDP_Simu/controllers to sys.path for imports
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_controllers_path = os.path.join(_project_root, "TDP_Simu", "controllers")
if _controllers_path not in sys.path:
    sys.path.insert(0, _controllers_path)
