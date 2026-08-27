import json
import numpy as np
import pandas as pd

class NaNSafeEncoder(json.JSONEncoder):
    """Custom JSON encoder that converts NaN, Infinity, and None to safe values"""
    def default(self, obj):
        if isinstance(obj, (np.floating, np.integer)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        if isinstance(obj, float):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return obj
        if pd.isna(obj):
            return None
        return super().default(obj)

def sanitize_value(value):
    """Recursively sanitize a value to remove NaN/Infinity"""
    if isinstance(value, dict):
        return {k: sanitize_value(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [sanitize_value(item) for item in value]
    elif isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    elif pd.isna(value):
        return None
    return value

def sanitize_dataframe_dict(df_dict):
    """Convert DataFrame.to_dict() output to remove NaN/Infinity values"""
    return sanitize_value(df_dict)
