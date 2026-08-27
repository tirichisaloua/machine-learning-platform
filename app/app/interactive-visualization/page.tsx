"use client"

import { useEffect, useState } from "react"
import Link from "next/link"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { ArrowLeft, AlertCircle, RefreshCw } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { RegressionCharts } from "@/components/visualizations/regression-charts"
import { ClassificationCharts } from "@/components/visualizations/classification-charts"
import { ClusteringCharts } from "@/components/visualizations/clustering-charts"

interface VisualizationData {
  success: boolean
  problem_type: string
  model_name: string
  data: {
    actual_vs_predicted?: any[]
    residuals?: any[]
    residuals_distribution?: any[]
    error_distribution?: any[]
    confusion_matrix?: any
    class_distribution?: any[]
    cluster_sizes?: any[]
    cluster_validation?: any[]
    metrics_summary?: any
  }
}

export default function InteractiveVisualizationPage() {
  const [vizData, setVizData] = useState<VisualizationData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>("")

  useEffect(() => {
    fetchVisualizationData()
  }, [])

  const fetchVisualizationData = async () => {
    try {
      setLoading(true)
      setError("")
      console.log("- Fetching interactive visualization data...")

      const response = await fetch("http://localhost:5000/api/visualization-data", {
        credentials: "include",
      })

      if (!response.ok) {
        throw new Error(`Failed to fetch visualization data: ${response.statusText}`)
      }

      const data: VisualizationData = await response.json()
      console.log("- Visualization data received:", data)
      setVizData(data)
    } catch (err: any) {
      console.error("- Visualization error:", err)
      setError(err.message || "Failed to load interactive visualizations")
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-7xl">
        <div className="text-center py-12">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-solid border-primary border-r-transparent mb-4" />
          <p className="text-muted-foreground">Loading interactive visualizations...</p>
        </div>
      </div>
    )
  }

  if (error || !vizData) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-7xl">
        <Alert variant="destructive" className="mb-6">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error || "Failed to load visualizations"}</AlertDescription>
        </Alert>
        <Button onClick={fetchVisualizationData} className="group">
          <RefreshCw className="mr-2 h-4 w-4 group-hover:rotate-180 transition-transform" />
          Try Again
        </Button>
      </div>
    )
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-7xl">
      {/* Header */}
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Interactive Visualizations</h1>
        <p className="text-muted-foreground">Dynamic, interactive charts for model evaluation</p>
        {vizData.model_name && <p className="text-sm text-muted-foreground">Model: {vizData.model_name}</p>}
      </div>

  
      {/* Visualizations Based on Problem Type */}
      {vizData.problem_type === "regression" && <RegressionCharts data={vizData.data} />}

      {vizData.problem_type === "classification" && <ClassificationCharts data={vizData.data} />}

      {vizData.problem_type === "clustering" && <ClusteringCharts data={vizData.data} />}

      {/* Navigation */}
      <div className="flex justify-between items-center mt-12 pt-8 border-t border-border">
        <Link href="/app/evaluation">
          <Button variant="outline" className="group bg-transparent">
            <ArrowLeft className="mr-2 h-4 w-4 group-hover:-translate-x-1 transition-transform" />
            Back to Evaluation
          </Button>
        </Link>
        <Button onClick={fetchVisualizationData} className="group">
          <RefreshCw className="mr-2 h-4 w-4 group-hover:rotate-180 transition-transform" />
          Refresh Data
        </Button>
      </div>
    </div>
  )
}
