export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000"

export const API_ENDPOINTS = {
  // Health check
  health: "/health",

  // Data import endpoints
  upload: "/upload", // This one stays without /api/
  datasetInfo: "/api/dataset",

  // Preprocessing endpoints
  preprocessing: "/api/preprocessing",

  // Model endpoints
  modelSelection: "/api/model_selection",
  train: "/api/train",
  results: "/api/results",

  // Export endpoints
  saveModel: "/save_model", // Need to verify this exists
  exportResults: "/export_results", // Need to verify this exists

  // Visualization endpoints
  advancedVisualization: "/advanced_visualization", // Need to verify this exists
  visualizationData: "/api/visualization-data",

  // Utility endpoints
  reset: "/api/reset",
} as const
