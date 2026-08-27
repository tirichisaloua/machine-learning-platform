"""
Algorithm Step Tracker Utility
Tracks intermediate steps and values during algorithm execution for visualization purposes
"""

import json
from typing import List, Dict, Any, Callable
import numpy as np


class AlgorithmStep:
    """Represents a single step in algorithm execution"""
    
    def __init__(
        self,
        step_number: int,
        title: str,
        description: str,
        data: Dict[str, Any],
        metrics: Dict[str, Any] = None,
        visual_data: Dict[str, Any] = None
    ):
        self.step_number = step_number
        self.title = title
        self.description = description
        self.data = data
        self.metrics = metrics or {}
        self.visual_data = visual_data or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert step to dictionary for JSON serialization"""
        return {
            'step_number': self.step_number,
            'title': self.title,
            'description': self.description,
            'data': self._serialize_data(self.data),
            'metrics': self._serialize_data(self.metrics),
            'visual_data': self._serialize_data(self.visual_data)
        }
    
    @staticmethod
    def _serialize_data(data: Any) -> Any:
        """Convert numpy arrays and special types to JSON-serializable format"""
        if isinstance(data, dict):
            return {k: AlgorithmStep._serialize_data(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [AlgorithmStep._serialize_data(item) for item in data]
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, (np.integer, np.floating)):
            return float(data) if isinstance(data, np.floating) else int(data)
        else:
            return data


class StepTracker:
    """Tracks all steps during algorithm execution"""
    
    def __init__(self, algorithm_name: str):
        self.algorithm_name = algorithm_name
        self.steps: List[AlgorithmStep] = []
        self.current_step = 0
    
    def add_step(
        self,
        title: str,
        description: str,
        data: Dict[str, Any],
        metrics: Dict[str, Any] = None,
        visual_data: Dict[str, Any] = None
    ) -> None:
        """Add a new step to the tracker"""
        step = AlgorithmStep(
            step_number=len(self.steps) + 1,
            title=title,
            description=description,
            data=data,
            metrics=metrics,
            visual_data=visual_data
        )
        self.steps.append(step)
        self._log_step(step)
    
    def _log_step(self, step: AlgorithmStep) -> None:
        """Log step to console for debugging"""
        print(f"\n[STEP {step.step_number}] {step.title}")
        print(f"Description: {step.description}")
        if step.metrics:
            print(f"Metrics: {step.metrics}")
        if step.data:
            print(f"Data keys: {list(step.data.keys())}")
    
    def get_all_steps(self) -> List[Dict[str, Any]]:
        """Get all steps as dictionaries"""
        return [step.to_dict() for step in self.steps]
    
    def to_json(self) -> str:
        """Convert all steps to JSON string"""
        return json.dumps({
            'algorithm': self.algorithm_name,
            'total_steps': len(self.steps),
            'steps': self.get_all_steps()
        }, default=str)
