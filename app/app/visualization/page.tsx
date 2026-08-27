"use client"

import { useEffect, useState } from "react"
import Link from "next/link"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { ArrowLeft, AlertCircle } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { getResults } from "@/lib/api-client"
import { DynamicVisualizations } from "@/components/dynamic-visualizations"

interface VisualizationResults {
  problem_type?: string
  model_name?: string
  visualizations?: Record<string, string>
  metrics?: Record<string, any>
  explanation?: {
    title: string
    primary_metric: string
    interpretation: string
    secondary_metric?: string
    secondary_interpretation?: string
    warnings?: string[]
  }
  X_vis?: any
  cluster_validation?: any
  centroids?: any
  n_clusters?: number
  X_vis_shape?: any
}

interface ApiResponse {
  success: boolean
  results?: VisualizationResults
  visualizations?: Record<string, string>
  explanation?: Record<string, unknown>
}

export default function VisualizationPage() {
  const [results, setResults] = useState<VisualizationResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>("")
  const [debugInfo, setDebugInfo] = useState<string>("")

  useEffect(() => {
    fetchResults()
  }, [])

  const fetchResults = async () => {
    try {
      setLoading(true)
      setError("")
      const data = (await getResults()) as ApiResponse

      console.log("- === VISUALIZATION PAGE DEBUG ===")
      console.log("- Full API response:", data)
      console.log("- results:", data?.results)
      console.log("- results.X_vis:", data?.results?.X_vis)
      console.log("- visualizations:", data?.visualizations)
      console.log("- problem_type:", data?.results?.problem_type)
      console.log("- Available viz keys:", Object.keys(data?.visualizations || {}))

      if (data?.results?.problem_type === "clustering") {
        console.log("-  CLUSTERING DETECTED")
        console.log("- cluster_validation:", data?.results?.cluster_validation)
        console.log("- centroids:", data?.results?.centroids)
        console.log("- n_clusters:", data?.results?.n_clusters)
        console.log("- X_vis_shape:", data?.results?.X_vis_shape)

        // Log visualization structure
        const clusterScatter = data?.visualizations?.["cluster_scatter"]
        if (clusterScatter) {
          console.log("- cluster_scatter type:", typeof clusterScatter)
          console.log("- cluster_scatter keys:", Object.keys(clusterScatter || {}))
        }
      }

      console.log("- ====================================")

      const apiVisualizations = data?.visualizations || data?.results?.visualizations || {}
      const apiResults = data?.results || {}
      const apiExplanation = data?.explanation || apiResults?.explanation

      if (data.success && (apiResults || apiVisualizations)) {
        const mergedResults: VisualizationResults = {
          ...apiResults,
          visualizations: apiVisualizations,
          explanation: apiExplanation as any,
        }

        setResults(mergedResults)
        setDebugInfo(
          JSON.stringify(
            {
              problem_type: mergedResults?.problem_type,
              model_name: mergedResults?.model_name,
              visualizations_count: Object.keys(mergedResults?.visualizations || {}).length,
              has_explanation: !!mergedResults?.explanation,
              visualization_keys: Object.keys(mergedResults?.visualizations || {}),
              X_vis_shape: (mergedResults as any)?.X_vis_shape,
              clustering_metrics:
                (mergedResults as any)?.problem_type === "clustering"
                  ? {
                      n_clusters: (mergedResults as any)?.n_clusters,
                      centroids_available: !!(mergedResults as any)?.centroids,
                      validation_curves: (mergedResults as any)?.cluster_validation?.length || 0,
                    }
                  : null,
            },
            null,
            2,
          ),
        )
      } else {
        setError("No evaluation results available. Please train a model first.")
      }
    } catch (err: any) {
      console.error("- Visualization fetch error:", err)
      setError(err.message || "Failed to load visualization data")
    } finally {
      setLoading(false)
    }
  }

  const visualizations = results?.visualizations || {}
  const explanation = results?.explanation
  const vizCount = Object.entries(visualizations).length

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-7xl">
        <div className="text-center py-12">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-solid border-primary border-r-transparent mb-4" />
          <p className="text-muted-foreground">Loading visualizations...</p>
        </div>
      </div>
    )
  }

  if (error || !results) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-7xl">
        <Alert variant="destructive" className="mb-6">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error || "No results available"}</AlertDescription>
        </Alert>
        <Link href="/app/evaluation">
          <Button>Go Back to Evaluation</Button>
        </Link>
      </div>
    )
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-7xl">
      {/* Header */}
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Model Visualizations</h1>
        <p className="text-muted-foreground">
          {explanation?.interpretation || "Visualizations of your model's performance"}
        </p>
        {results.model_name && <p className="text-sm text-muted-foreground">Model: {results.model_name}</p>}
     { /*  {results.problem_type && <p className="text-sm text-muted-foreground">Problem Type: {results.problem_type}</p>} */}
      </div>

     

      <DynamicVisualizations
        problemType={results.problem_type || "unknown"}
        availableVisualizations={visualizations}
        modelName={results.model_name}
        metrics={results.metrics}
        X_vis={results.X_vis}
        cluster_validation={results.cluster_validation}
        centroids={results.centroids}
        n_clusters={results.n_clusters}
        X_vis_shape={results.X_vis_shape}
      />

      {/* Navigation */}
      <div className="flex justify-between items-center mt-12 pt-8 border-t border-border">
        <Link href="/app/evaluation">
          <Button variant="outline" className="group bg-transparent">
            <ArrowLeft className="mr-2 h-4 w-4 group-hover:-translate-x-1 transition-transform" />
            Back to Evaluation
          </Button>
        </Link>
        <Link href="/app/export">
          <Button className="bg-primary hover:bg-primary/90 text-primary-foreground">Next: Export Results</Button>
        </Link>
      </div>
    </div>
  )
}
