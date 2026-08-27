import json
import numpy as np
import pandas as pd

class NaNSafeEncoder(json.JSONEncoder):
    """Custom JSON encoder that converts NaN, Infinity, and None to safe values"""
    def default(self, obj):
        if isinstance(obj, (np.floating, np.integer)):
            # Convert numpy types to Python native types
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        if isinstance(obj, (float, int)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return obj
        if pd.isna(obj):
            return None
        return super().default(obj)

def sanitize_dataframe_dict(df_dict):
    """Convert DataFrame.to_dict() output to remove NaN/Infinity values"""
    if isinstance(df_dict, dict):
        return {k: sanitize_dataframe_dict(v) for k, v in df_dict.items()}
    elif isinstance(df_dict, list):
        return [sanitize_dataframe_dict(item) for item in df_dict]
    elif isinstance(df_dict, float):
        if np.isnan(df_dict) or np.isinf(df_dict):
            return None
        return df_dict
    elif pd.isna(df_dict):
        return None
    return df_dict
