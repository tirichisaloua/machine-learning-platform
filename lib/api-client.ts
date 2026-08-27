import { API_BASE_URL, API_ENDPOINTS } from "./api-config"

async function checkBackendConnection(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal: AbortSignal.timeout(2000), // 2 second timeout
    })
    return response.ok
  } catch {
    return false
  }
}

export async function uploadDataset(file: File) {
  console.log("[REACT] Uploading file:", file.name)
  console.log("[REACT] API URL:", `${API_BASE_URL}${API_ENDPOINTS.upload}`)

  const isConnected = await checkBackendConnection()
  if (!isConnected) {
    console.error("[REACT] Cannot connect to Flask backend at", API_BASE_URL)
    throw new Error(
      `Cannot connect to Flask backend at ${API_BASE_URL}. Please ensure Flask is running with: python ui/app.py`,
    )
  }

  const formData = new FormData()
  formData.append("dataset", file)

  try {
    const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.upload}`, {
      method: "POST",
      body: formData,
      credentials: "include",
    })

    console.log("[REACT] Response status:", response.status)

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ error: response.statusText }))
      throw new Error(errorData.error || `Upload failed: ${response.statusText}`)
    }

    const data = await response.json()
    console.log("[REACT] Upload successful:", data)
    return data
  } catch (error) {
    console.error("[REACT] Upload error:", error)
    throw error
  }
}

// Get dataset information
export async function getDatasetInfo() {
  console.log("- Calling getDatasetInfo API...")
  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.datasetInfo}`, {
    credentials: "include",
  })

  console.log("- Dataset info response status:", response.status)

  if (!response.ok) {
    const errorText = await response.text()
    console.error("- Dataset info error:", errorText)
    throw new Error(`Failed to fetch dataset info: ${response.statusText}`)
  }

  const data = await response.json()
  console.log("- Dataset info data:", data)
  return data
}

// Submit preprocessing configuration
export async function applyPreprocessing(config: {
  missing_strategy: string
  encode_categorical: boolean
  normalize: boolean
}) {
  console.log("- Applying preprocessing with config:", config)
  console.log("- Calling endpoint:", `${API_BASE_URL}${API_ENDPOINTS.preprocessing}`)

  const formData = new FormData()
  formData.append("missing_strategy", config.missing_strategy)
  formData.append("encode_categorical", config.encode_categorical ? "on" : "off")
  formData.append("normalize", config.normalize ? "on" : "off")

  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.preprocessing}`, {
    method: "POST",
    body: formData,
    credentials: "include",
  })

  console.log("- Preprocessing response status:", response.status)

  if (!response.ok) {
    const errorText = await response.text()
    console.error("- Preprocessing error:", errorText)
    throw new Error(`Preprocessing failed: ${response.statusText}`)
  }

  const data = await response.json()
  console.log("- Preprocessing successful:", data)
  return data
}

// Submit model selection
export async function selectModel(config: {
  problem_type: string
  model_name: string
  target_column?: string
  n_clusters?: number
}) {
  console.log("- Submitting model selection:", config)
  console.log("- Calling endpoint:", `${API_BASE_URL}${API_ENDPOINTS.modelSelection}`)

  const formData = new FormData()
  formData.append("problem_type", config.problem_type)
  formData.append("model_name", config.model_name)
  if (config.target_column) {
    formData.append("target_column", config.target_column)
  }
  if (config.n_clusters !== undefined) {
    formData.append("n_clusters", config.n_clusters.toString())
  }

  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.modelSelection}`, {
    method: "POST",
    body: formData,
    credentials: "include",
  })

  console.log("- Model selection response status:", response.status)

  if (!response.ok) {
    const errorText = await response.text()
    console.error("- Model selection error:", errorText)
    throw new Error(`Model selection failed: ${response.statusText}`)
  }

  const data = await response.json()
  console.log("- Model selection response data:", data)
  return data
}

// Train the model
export async function trainModel(config: {
  test_size: number
  n_clusters?: number
}) {
  console.log("- Training model with config:", config)
  console.log("- Calling endpoint:", `${API_BASE_URL}${API_ENDPOINTS.train}`)

  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.train}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(config),
    credentials: "include",
  })

  console.log("- Training response status:", response.status)

  if (!response.ok) {
    const errorText = await response.text()
    console.error("- Training error:", errorText)
    throw new Error(`Training failed: ${response.statusText}`)
  }

  return response
}

// Get training results
export async function getResults() {
  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.results}`, {
    credentials: "include",
  })

  if (!response.ok) {
    throw new Error(`Failed to fetch results: ${response.statusText}`)
  }

  return response.json()
}

// Save trained model
export async function saveModel() {
  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.saveModel}`, {
    method: "POST",
    credentials: "include",
  })

  if (!response.ok) {
    throw new Error(`Failed to save model: ${response.statusText}`)
  }

  return response.blob()
}

// Export results
export async function exportResults(format = "json") {
  const formData = new FormData()
  formData.append("format", format)

  const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.exportResults}`, {
    method: "POST",
    body: formData,
    credentials: "include",
  })

  if (!response.ok) {
    throw new Error(`Failed to export results: ${response.statusText}`)
  }

  return response.blob()
}

// Fetch interactive visualization data
export async function getVisualizationData() {
  console.log("- Fetching interactive visualization data...")

  const response = await fetch(`${API_BASE_URL}/api/visualization-data`, {
    credentials: "include",
  })

  if (!response.ok) {
    throw new Error(`Failed to fetch visualization data: ${response.statusText}`)
  }

  return response.json()
}

// Load sample datasets
export async function loadSampleDataset(datasetName: string) {
  console.log("[REACT] Loading sample dataset:", datasetName)
  const response = await fetch(`${API_BASE_URL}/api/sample-dataset`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ dataset_name: datasetName }),
    credentials: "include",
  })

  console.log("[REACT] Sample dataset response status:", response.status)

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ error: response.statusText }))
    throw new Error(errorData.error || `Failed to load sample dataset: ${response.statusText}`)
  }

  const data = await response.json()
  console.log("[REACT] Sample dataset loaded:", data)
  return data
}

// Upload from URL
export async function uploadFromUrl(url: string) {
  console.log("[REACT] Uploading from URL:", url)
  const response = await fetch(`${API_BASE_URL}/api/upload-from-url`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ url }),
    credentials: "include",
  })

  console.log("[REACT] URL upload response status:", response.status)

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ error: response.statusText }))
    throw new Error(errorData.error || `Failed to upload from URL: ${response.statusText}`)
  }

  const data = await response.json()
  console.log("[REACT] URL upload successful:", data)
  return data
}
