"use client"

import { useState, useEffect } from "react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { ArrowRight, Loader2, AlertCircle } from "lucide-react"
import { trainModel, getDatasetInfo } from "@/lib/api-client"

interface TrainingLog {
  message: string
  type: "info" | "success" | "error"
}

interface DatasetMetadata {
  filename: string
  shape: [number, number]
  columns: string[]
}

export default function TrainingPage() {
  const router = useRouter()
  const [isTraining, setIsTraining] = useState(false)
  const [trainingComplete, setTrainingComplete] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [trainingResults, setTrainingResults] = useState<any>(null)
  const [modelInfo, setModelInfo] = useState<any>(null)
  const [datasetMetadata, setDatasetMetadata] = useState<DatasetMetadata | null>(null)
  const [logs, setLogs] = useState<TrainingLog[]>([])
  const [loadingInfo, setLoadingInfo] = useState(true)

  useEffect(() => {
    const loadModelInfo = async () => {
      try {
        console.log("- Loading model and dataset info for training page...")
        const dataInfo = await getDatasetInfo()
        console.log("- Dataset info received:", dataInfo)

        setDatasetMetadata({
          filename: dataInfo.filename || "dataset.csv",
          shape: dataInfo.shape || [0, 0],
          columns: dataInfo.columns || [],
        })

        const actualModelName = dataInfo.model_name
        const actualProblemType = dataInfo.problem_type
        const actualTargetColumn = dataInfo.target_column
        const actualNClusters = dataInfo.n_clusters

        if (!actualModelName || !actualProblemType) {
          console.warn("- Model info incomplete from backend:", {
            model_name: actualModelName,
            problem_type: actualProblemType,
            target_column: actualTargetColumn,
            n_clusters: actualNClusters,
          })
          setError("Model selection not found. Please go back and select a model.")
          setLoadingInfo(false)
          return
        }

        setModelInfo({
          problemType: actualProblemType,
          modelName: actualModelName,
          targetColumn: actualTargetColumn || "N/A",
          nClusters: actualNClusters || 3,
        })

        console.log("- Model info set:", {
          problemType: actualProblemType,
          modelName: actualModelName,
          targetColumn: actualTargetColumn,
          nClusters: actualNClusters,
        })
      } catch (err) {
        console.error("- Error loading model info:", err)
        setError("Failed to load model information. Please go back and select a model.")
      } finally {
        setLoadingInfo(false)
      }
    }
    loadModelInfo()
  }, [])

  useEffect(() => {
    if (modelInfo && !isTraining && !trainingComplete && !error) {
      handleTrain()
    }
  }, [modelInfo])

  const addLog = (message: string, type: "info" | "success" | "error" = "info") => {
    setLogs((prev) => [...prev, { message, type }])
  }

  const generateTrainingLogs = (startTime: number, endTime: number, response: any) => {
    const logs: TrainingLog[] = []

    logs.push({ message: "Initializing model training", type: "info" })
    logs.push({ message: `Model: ${modelInfo?.modelName || "Unknown"}`, type: "info" })
    logs.push({ message: `Problem Type: ${modelInfo?.problemType || "Unknown"}`, type: "info" })

    if (modelInfo?.problemType === "clustering") {
      logs.push({ message: `Number of Clusters: ${modelInfo?.nClusters || 3}`, type: "info" })
    } else {
      logs.push({ message: `Target Variable: ${modelInfo?.targetColumn || "N/A"}`, type: "info" })
    }

    if (datasetMetadata) {
      logs.push({ message: `Dataset: ${datasetMetadata.filename}`, type: "info" })
      const [samples, totalCols] = datasetMetadata.shape
      const featureCount = totalCols - (modelInfo?.problemType !== "clustering" ? 1 : 0)
      logs.push({ message: `Samples: ${samples} | Features: ${featureCount}`, type: "info" })
    }

    const testSize = response.results?.test_size || 0.2
    const trainSize = 1 - testSize
    logs.push({
      message: `Train/Test Split: ${Math.round(trainSize * 100)}% / ${Math.round(testSize * 100)}%`,
      type: "info",
    })

    if (response.results?.hyperparameters) {
      const params = Object.entries(response.results.hyperparameters)
        .map(([key, value]) => `${key}=${value}`)
        .join(", ")
      logs.push({ message: `Hyperparameters: ${params}`, type: "info" })
    }

    if (response.results?.n_clusters !== undefined) {
      logs.push({ message: `Clusters Used: ${response.results.n_clusters}`, type: "info" })
    }

    logs.push({ message: "Training started", type: "info" })

    const results = response.results
    if (results) {
      if (results.accuracy !== undefined) {
        logs.push({
          message: `Accuracy: ${(results.accuracy * 100).toFixed(2)}%`,
          type: "info",
        })
      }
      if (results.precision !== undefined) {
        logs.push({
          message: `Precision: ${(results.precision * 100).toFixed(2)}%`,
          type: "info",
        })
      }
      if (results.recall !== undefined) {
        logs.push({
          message: `Recall: ${(results.recall * 100).toFixed(2)}%`,
          type: "info",
        })
      }
      if (results.f1_score !== undefined) {
        logs.push({ message: `F1 Score: ${results.f1_score.toFixed(3)}`, type: "info" })
      }
      if (results.mse !== undefined) {
        logs.push({ message: `MSE: ${results.mse.toFixed(4)}`, type: "info" })
      }
      if (results.r2_score !== undefined) {
        logs.push({ message: `R² Score: ${results.r2_score.toFixed(4)}`, type: "info" })
      }
      if (results.silhouette_score !== undefined) {
        logs.push({
          message: `Silhouette Score: ${results.silhouette_score.toFixed(4)}`,
          type: "info",
        })
      }
    }

    logs.push({ message: "Training completed successfully", type: "success" })

    const trainingTime = ((endTime - startTime) / 1000).toFixed(1)
    logs.push({ message: `Total training time: ${trainingTime}s`, type: "info" })

    return logs
  }

  const handleTrain = async () => {
    setIsTraining(true)
    setError(null)
    setLogs([])

    try {
      const startTime = Date.now()

      const trainConfig = {
        test_size: 0.2,
      }

      if (modelInfo?.problemType === "clustering") {
        console.log("- Clustering config:", {
          nClusters: modelInfo.nClusters,
          type: typeof modelInfo.nClusters,
          isDefined: modelInfo.nClusters !== undefined,
        })

        if (modelInfo.nClusters === undefined || modelInfo.nClusters === null) {
          throw new Error(
            "Number of clusters is not defined. Please return to model selection and enter the number of clusters.",
          )
        }

        trainConfig.n_clusters = modelInfo.nClusters
      }

      console.log("- Calling trainModel API with config:", trainConfig)
      const response = await trainModel(trainConfig)

      const data = await response.json()
      console.log("- Training response:", data)

      if (!data.success) {
        throw new Error(data.error || "Training failed")
      }

      const endTime = Date.now()

      const trainingLogs = generateTrainingLogs(startTime, endTime, data)
      setLogs(trainingLogs)

      setTrainingResults({
        ...data.results,
        trainingTime: ((endTime - startTime) / 1000).toFixed(1),
      })
      setTrainingComplete(true)
    } catch (err: any) {
      console.error("- Training error:", err)
      setError(err.message || "Training failed")
      addLog(`Error: ${err.message}`, "error")
    } finally {
      setIsTraining(false)
    }
  }

  const getPrimaryMetric = () => {
    if (!trainingResults) return null

    if (trainingResults.accuracy !== undefined) {
      return {
        label: "Accuracy",
        value: `${(trainingResults.accuracy * 100).toFixed(1)}%`,
      }
    }
    if (trainingResults.r2_score !== undefined) {
      return {
        label: "R² Score",
        value: trainingResults.r2_score.toFixed(3),
      }
    }
    if (trainingResults.silhouette_score !== undefined) {
      return {
        label: "Silhouette",
        value: trainingResults.silhouette_score.toFixed(3),
      }
    }
    return null
  }

  const primaryMetric = getPrimaryMetric()

  return (
    <div className="container mx-auto px-6 py-8 max-w-5xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Model Training</h1>
        <p className="text-muted-foreground">Train your model and monitor the progress</p>
      </div>

      {!loadingInfo && error && (
        <Card className="glass-card p-6 mb-6 border-destructive/50">
          <div className="flex items-start gap-3">
            <AlertCircle className="h-5 w-5 mt-0.5 text-destructive flex-shrink-0" />
            <div className="flex-1">
              <div className="text-destructive font-semibold">Model Not Selected</div>
              <div className="text-sm text-muted-foreground mt-2 mb-4">{error}</div>
              <Link href="/app/model-selection">
                <Button variant="outline" className="bg-transparent">
                  Go Back to Model Selection
                </Button>
              </Link>
            </div>
          </div>
        </Card>
      )}

      {loadingInfo && (
        <Card className="glass-card p-6 mb-6">
          <div className="flex items-center gap-3">
            <Loader2 className="h-5 w-5 animate-spin text-primary" />
            <span className="text-muted-foreground">Loading model information...</span>
          </div>
        </Card>
      )}

      {!loadingInfo && modelInfo && (
        <Card className="glass-card p-6 mb-6">
          <h3 className="font-semibold mb-4">Selected Model</h3>
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
            <div className="space-y-3 flex-1">
              <div>
                <div className="text-sm text-muted-foreground mb-1">Model Name</div>
                <div className="font-medium text-lg">{modelInfo.modelName}</div>
              </div>
              <div>
                <div className="text-sm text-muted-foreground mb-1">Description</div>
                <div className="text-sm">
                  {modelInfo.problemType === "regression" && "Predicting continuous values"}
                  {modelInfo.problemType === "classification" && "Predicting categorical classes"}
                  {modelInfo.problemType === "clustering" && "Grouping similar data points"}
                </div>
              </div>
              {modelInfo.problemType !== "clustering" && (
                <div>
                  <div className="text-sm text-muted-foreground mb-1">Target Variable</div>
                  <div className="text-sm font-mono bg-muted/30 px-2 py-1 rounded inline-block">
                    {modelInfo.targetColumn}
                  </div>
                </div>
              )}
            </div>
            <span className="px-3 py-1.5 text-sm font-medium rounded-full bg-accent/10 text-accent border border-accent/20 capitalize h-fit">
              {modelInfo.problemType}
            </span>
          </div>
        </Card>
      )}

      <Card className="glass-card p-6 mb-6">
        <h3 className="font-semibold mb-4">Training Progress</h3>
        <div className="space-y-4">
          <div>
            <div className="flex justify-between text-sm mb-2">
              <span className="text-muted-foreground">Progress</span>
              <span className="font-medium">
                {isTraining && "Training..."}
                {trainingComplete && "Complete"}
                {!isTraining && !trainingComplete && "Pending"}
              </span>
            </div>
            <div className="h-2 bg-muted rounded-full overflow-hidden">
              <div
                className={`h-full bg-gradient-to-r from-primary to-accent rounded-full transition-all duration-500 ${
                  trainingComplete ? "w-full" : isTraining ? "w-3/4 animate-pulse" : "w-0"
                }`}
              />
            </div>
          </div>

          {trainingResults && (
            <div className="grid grid-cols-2 gap-4 pt-2">
              <div className="glass-card p-4 rounded-lg">
                <div className="text-xs text-muted-foreground mb-1">Training Time</div>
                <div className="text-2xl font-bold text-primary">{trainingResults.trainingTime}s</div>
              </div>
              {primaryMetric && (
                <div className="glass-card p-4 rounded-lg">
                  <div className="text-xs text-muted-foreground mb-1">{primaryMetric.label}</div>
                  <div className="text-2xl font-bold text-accent">{primaryMetric.value}</div>
                </div>
              )}
            </div>
          )}
        </div>
      </Card>

      <Card className="glass-card p-6 mb-8">
        <h3 className="font-semibold mb-4">Training Log</h3>
        <div className="bg-background/80 rounded-lg p-4 font-mono text-xs space-y-1 max-h-64 overflow-y-auto">
          {logs.length === 0 && (
            <div className="text-muted-foreground text-center py-4">
              {isTraining ? "Initializing..." : "No logs yet"}
            </div>
          )}
          {logs.map((log, index) => (
            <div
              key={index}
              className={
                log.type === "success"
                  ? "text-chart-3"
                  : log.type === "error"
                    ? "text-destructive"
                    : "text-muted-foreground"
              }
            >
              [{log.type.toUpperCase()}] {log.message}
            </div>
          ))}
          {isTraining && (
            <div className="flex items-center gap-2 text-primary">
              <Loader2 className="h-3 w-3 animate-spin" />
              <span>Training in progress...</span>
            </div>
          )}
        </div>
      </Card>

      <div className="flex justify-between">
        <Link href="/app/model-selection">
          <Button variant="outline">Back to Model Selection</Button>
        </Link>
        {trainingComplete && (
          <Link href="/app/evaluation">
            <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group">
              Next: Evaluation
              <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
            </Button>
          </Link>
        )}
      </div>
    </div>
  )
}
