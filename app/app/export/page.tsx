"use client"

import { useEffect, useState } from "react"
import Link from "next/link"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Download, FileJson, FileCode, Package, AlertCircle } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { getResults } from "@/lib/api-client"

interface ExportResults {
  model_name?: string
  problem_type?: string
  accuracy?: number
  precision?: number
  recall?: number
  f1_score?: number
  r2?: number
  rmse?: number
  mae?: number
  mse?: number
  silhouette_score?: number
  davies_bouldin_score?: number
  calinski_harabasz_score?: number
  inertia?: number
  training_time?: number
  test_size?: number
  feature_names?: string[]
  n_features?: number
  metrics?: Record<string, any>
  metadata?: {
    train_samples?: number
    test_samples?: number
  }
}

export default function ExportPage() {
  const [results, setResults] = useState<ExportResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>("")
  const [exporting, setExporting] = useState(false)

  useEffect(() => {
    fetchResults()
  }, [])

  const fetchResults = async () => {
    try {
      setLoading(true)
      setError("")
      const data = await getResults()
      if (data.success && data.results) {
        setResults(data.results)
      } else {
        setError("No training results available. Please train a model first.")
      }
    } catch (err: any) {
      setError(err.message || "Failed to load results")
    } finally {
      setLoading(false)
    }
  }

  const getMetricValue = (key: string, defaultValue = 0): number => {
    if (results?.[key as keyof ExportResults] !== undefined) {
      return results[key as keyof ExportResults] as number
    }
    if (results?.metrics?.[key] !== undefined) {
      return results.metrics[key]
    }
    return defaultValue
  }

  const generateCode = (): string => {
    const modelName = results?.model_name || "model"
    const isClassification = results?.problem_type === "classification" || results?.accuracy !== undefined
    const isRegression = results?.problem_type === "regression" || results?.r2 !== undefined
    const isClustering = results?.problem_type === "clustering" || results?.silhouette_score !== undefined

    let code = `# Load the trained model
import pickle

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare your data
import pandas as pd
X_new = pd.read_csv('new_data.csv')`

    if (isClassification) {
      code += `

# Make predictions
predictions = model.predict(X_new)

# Get prediction probabilities
if hasattr(model, 'predict_proba'):
    probabilities = model.predict_proba(X_new)
    print(f"Probabilities: {probabilities}")

print(f"Predictions: {predictions}")`
    } else if (isRegression) {
      code += `

# Make predictions
predictions = model.predict(X_new)

# Get prediction intervals (if supported)
if hasattr(model, 'get_prediction'):
    intervals = model.get_prediction(X_new)
    print(f"Intervals: {intervals}")

print(f"Predicted values: {predictions}")`
    } else if (isClustering) {
      code += `

# Predict cluster assignments
cluster_labels = model.predict(X_new)
print(f"Cluster assignments: {cluster_labels}")

# Get cluster centers (if available)
if hasattr(model, 'cluster_centers_'):
    print(f"Cluster centers: {model.cluster_centers_}")`
    }

    return code
  }

  const handleExportModel = async (format: "pkl" | "h5" | "onnx") => {
    setExporting(true)
    try {
      const endpoint =
        format === "pkl" ? "/export_model_pkl" : format === "h5" ? "/export_model_h5" : "/export_model_onnx"

      const response = await fetch(`http://localhost:5000${endpoint}`, {
        method: "POST",
        credentials: "include",
      })

      if (!response.ok) {
        throw new Error(`Failed to export model as ${format}`)
      }

      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `model.${format}`
      document.body.appendChild(a)
      a.click()
      window.URL.revokeObjectURL(url)
      document.body.removeChild(a)
    } catch (err: any) {
      setError(`Export failed: ${err.message}`)
    } finally {
      setExporting(false)
    }
  }

  const handleExportMetrics = async () => {
    setExporting(true)
    try {
      const metricsData = {
        model_name: results?.model_name,
        problem_type: results?.problem_type,
        metrics: {
          ...(results?.accuracy !== undefined && { accuracy: results.accuracy }),
          ...(results?.precision !== undefined && { precision: results.precision }),
          ...(results?.recall !== undefined && { recall: results.recall }),
          ...(results?.f1_score !== undefined && { f1_score: results.f1_score }),
          ...(results?.r2 !== undefined && { r2: results.r2 }),
          ...(results?.rmse !== undefined && { rmse: results.rmse }),
          ...(results?.mae !== undefined && { mae: results.mae }),
          ...(results?.mse !== undefined && { mse: results.mse }),
          ...(results?.silhouette_score !== undefined && { silhouette_score: results.silhouette_score }),
        },
        training_time: results?.training_time,
      }

      const dataStr = JSON.stringify(metricsData, null, 2)
      const dataUri = "data:application/json;charset=utf-8," + encodeURIComponent(dataStr)

      const a = document.createElement("a")
      a.href = dataUri
      a.download = "metrics.json"
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
    } catch (err: any) {
      setError(`Export failed: ${err.message}`)
    } finally {
      setExporting(false)
    }
  }

  const handleExportPDF = async () => {
    setExporting(true)
    try {
      const response = await fetch("http://localhost:5000/export_pdf", {
        method: "POST",
        credentials: "include",
      })

      if (!response.ok) {
        throw new Error("Failed to export PDF report")
      }

      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = "report.pdf"
      document.body.appendChild(a)
      a.click()
      window.URL.revokeObjectURL(url)
      document.body.removeChild(a)
    } catch (err: any) {
      setError(`Export failed: ${err.message}`)
    } finally {
      setExporting(false)
    }
  }

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(generateCode())
      // You could show a toast notification here
      alert("Code copied to clipboard!")
    } catch {
      setError("Failed to copy code")
    }
  }

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-5xl">
        <div className="text-center py-12">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-solid border-primary border-r-transparent mb-4" />
          <p className="text-muted-foreground">Loading training results...</p>
        </div>
      </div>
    )
  }

  if (error && !results) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-5xl">
        <Alert variant="destructive" className="mb-6">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
        <Link href="/app/training">
          <Button>Go Back to Training</Button>
        </Link>
      </div>
    )
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-5xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Export Results</h1>
        <p className="text-muted-foreground">Download your trained model and analysis results</p>
        {results?.model_name && <p className="text-sm text-muted-foreground">Model: {results.model_name}</p>}
      </div>

      {error && (
        <Alert variant="destructive" className="mb-6">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {/* Export options */}
      <div className="grid md:grid-cols-2 gap-6 mb-8">
        <Card className="glass-card p-6">
          <div className="flex items-center gap-3 mb-4">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 border border-primary/20">
              <Package className="h-5 w-5 text-primary" />
            </div>
            <div>
              <h3 className="font-semibold">Export Model</h3>
              <p className="text-sm text-muted-foreground">Download trained model files</p>
            </div>
          </div>
          <div className="space-y-3">
            <Button
              variant="outline"
              className="w-full justify-start bg-transparent"
              onClick={() => handleExportModel("pkl")}
              disabled={exporting}
            >
              <Download className="mr-2 h-4 w-4" />
              Download as .pkl (Pickle)
            </Button>
          </div>
        </Card>

        <Card className="glass-card p-6">
          <div className="flex items-center gap-3 mb-4">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent/10 border border-accent/20">
              <FileJson className="h-5 w-5 text-accent" />
            </div>
            <div>
              <h3 className="font-semibold">Export Results</h3>
              <p className="text-sm text-muted-foreground">Download analysis and metrics</p>
            </div>
          </div>
          <div className="space-y-3">
            <Button
              variant="outline"
              className="w-full justify-start bg-transparent"
              onClick={handleExportMetrics}
              disabled={exporting}
            >
              <Download className="mr-2 h-4 w-4" />
              Download Metrics (JSON)
            </Button>
            <Button
              variant="outline"
              className="w-full justify-start bg-transparent"
              onClick={handleExportPDF}
              disabled={exporting}
            >
              <Download className="mr-2 h-4 w-4" />
              Download Report (PDF)
            </Button>
          </div>
        </Card>
      </div>

      {/* Code export */}
      <Card className="glass-card p-6 mb-8">
        <div className="flex items-center gap-3 mb-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-chart-3/10 border border-chart-3/20">
            <FileCode className="h-5 w-5 text-chart-3" />
          </div>
          <div>
            <h3 className="font-semibold">Export Code</h3>
            <p className="text-sm text-muted-foreground">Generate production-ready code</p>
          </div>
        </div>
        <div className="bg-background/80 rounded-lg p-4 font-mono text-xs mb-4 max-h-64 overflow-y-auto">
          <pre className="text-muted-foreground">{generateCode()}</pre>
        </div>
        <Button variant="outline" className="w-full bg-transparent" onClick={handleCopyCode}>
          <Download className="mr-2 h-4 w-4" />
          Copy to Clipboard
        </Button>
      </Card>
    </div>
  )
}
