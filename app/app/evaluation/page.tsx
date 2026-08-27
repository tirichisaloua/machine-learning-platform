"use client"

import { useEffect, useState } from "react"
import Link from "next/link"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { ArrowRight, AlertCircle } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { getResults } from "@/lib/api-client"
import React from "react"

interface EvaluationResults {
  // Regression metrics
  mse?: number
  rmse?: number
  mae?: number
  r2?: number

  // Regression metrics from metrics object (alternative structure)
  metrics?: {
    mae_test?: number
    mse_test?: number
    rmse_test?: number
    r2_test?: number
    mae_train?: number
    mse_train?: number
    rmse_train?: number
    r2_train?: number
  }

  // Classification metrics
  accuracy?: number
  precision?: number
  recall?: number
  f1_score?: number
  confusion_matrix?: number[][]
  classification_report?: Record<string, any>

  // Clustering metrics
  silhouette_score?: number
  davies_bouldin_score?: number
  calinski_harabasz_score?: number
  inertia?: number // Add inertia to interface

  // Common fields
  problem_type?: string
  model_name?: string
  test_size?: number
  training_time?: number

  // Visualizations
  visualizations?: {
    actual_vs_predicted?: string
    residuals?: string
    residuals_distribution?: string
    error_distribution?: string
  }
}

export default function EvaluationPage() {
  const [results, setResults] = useState<EvaluationResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>("")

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
        setError("No evaluation results available. Please train a model first.")
      }
    } catch (err: any) {
      console.error(" Evaluation error:", err)
      setError(err.message || "Failed to load evaluation results")
    } finally {
      setLoading(false)
    }
  }

  const getRegressionMetric = (key: "mae" | "mse" | "rmse" | "r2"): number | null => {
    if (results?.[key] !== undefined) {
      const value = results[key] as number
      if (value !== 0) {
        return value
      }
    }

    if (results?.metrics) {
      const metricKey = `${key}_test` as keyof EvaluationResults["metrics"]
      const value = results.metrics[metricKey] as number | undefined
      if (value !== undefined && value !== 0) {
        return value
      }
    }

    if (key === "mse") {
      const rmseValue = getRegressionMetric("rmse")
      if (rmseValue !== null && rmseValue > 0) {
        return rmseValue * rmseValue
      }
    }

    return null
  }

  const hasMetricData = (key: "mae" | "mse" | "rmse" | "r2"): boolean => {
    return getRegressionMetric(key) !== null
  }

  const isRegression =
    results?.problem_type === "regression" ||
    getRegressionMetric("r2") !== null ||
    results?.metrics?.r2_test !== undefined
  const isClassification = results?.problem_type === "classification" || results?.accuracy !== undefined
  const isClustering = results?.problem_type === "clustering" || results?.silhouette_score !== undefined

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-6xl">
        <div className="text-center py-12">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-solid border-primary border-r-transparent mb-4" />
          <p className="text-muted-foreground">Loading evaluation results...</p>
        </div>
      </div>
    )
  }

  if (error || !results) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-6xl">
        <Alert variant="destructive" className="mb-6">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error || "No results available"}</AlertDescription>
        </Alert>
        <Link href="/app/training">
          <Button>Go Back to Training</Button>
        </Link>
      </div>
    )
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-6xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Model Evaluation</h1>
        <p className="text-muted-foreground">Analyze your model's performance with comprehensive metrics</p>
        {results.model_name && <p className="text-sm text-muted-foreground">Model: {results.model_name}</p>}
      </div>

      {/* Classification Metrics */}
      {isClassification && (
        <>
          <div className="grid md:grid-cols-4 gap-4 mb-8">
            <Card className="glass-card p-6">
              <div className="text-sm text-muted-foreground mb-1">Accuracy</div>
              <div className="text-3xl font-bold text-primary">{((results.accuracy || 0) * 100).toFixed(1)}%</div>
            </Card>
            <Card className="glass-card p-6">
              <div className="text-sm text-muted-foreground mb-1">Precision</div>
              <div className="text-3xl font-bold text-accent">{((results.precision || 0) * 100).toFixed(1)}%</div>
            </Card>
            <Card className="glass-card p-6">
              <div className="text-sm text-muted-foreground mb-1">Recall</div>
              <div className="text-3xl font-bold text-chart-3">{((results.recall || 0) * 100).toFixed(1)}%</div>
            </Card>
            <Card className="glass-card p-6">
              <div className="text-sm text-muted-foreground mb-1">F1 Score</div>
              <div className="text-3xl font-bold text-chart-4">{((results.f1_score || 0) * 100).toFixed(1)}%</div>
            </Card>
          </div>

          {/* Confusion Matrix */}
          {results.confusion_matrix && results.confusion_matrix.length > 0 && (
            <Card className="glass-card p-6 mb-6">
              <h3 className="font-semibold mb-6">Confusion Matrix</h3>
              <div className="overflow-x-auto">
                <div
                  className="inline-grid gap-2"
                  style={{ gridTemplateColumns: `repeat(${results.confusion_matrix.length + 1}, minmax(80px, 1fr))` }}
                >
                  <div />
                  {results.confusion_matrix.map((_, idx) => (
                    <div key={idx} className="text-center text-sm font-medium text-muted-foreground">
                      Class {idx}
                    </div>
                  ))}
                  {results.confusion_matrix.map((row, i) => (
                    <React.Fragment key={`row-${i}`}>
                      <div
                        key={`label-${i}`}
                        className="text-right text-sm font-medium text-muted-foreground flex items-center justify-end pr-2"
                      >
                        Class {i}
                      </div>
                      {row.map((value, j) => (
                        <div
                          key={`${i}-${j}`}
                          className={`rounded-lg p-4 text-center font-bold ${
                            i === j ? "bg-primary/80 text-2xl" : "bg-muted/20 text-sm"
                          }`}
                        >
                          {value}
                        </div>
                      ))}
                    </React.Fragment>
                  ))}
                </div>
              </div>
            </Card>
          )}

          {/* Classification Report */}
          {results.classification_report && (
            <Card className="glass-card p-6 mb-8">
              <h3 className="font-semibold mb-4">Classification Report</h3>
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr className="border-b border-border">
                      <th className="text-left py-3 px-4 font-medium text-sm">Class</th>
                      <th className="text-left py-3 px-4 font-medium text-sm">Precision</th>
                      <th className="text-left py-3 px-4 font-medium text-sm">Recall</th>
                      <th className="text-left py-3 px-4 font-medium text-sm">F1-Score</th>
                      <th className="text-left py-3 px-4 font-medium text-sm">Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(results.classification_report)
                      .filter(([key]) => !["accuracy", "macro avg", "weighted avg"].includes(key))
                      .map(([className, metrics]: [string, any]) => (
                        <tr key={className} className="border-b border-border/50">
                          <td className="py-3 px-4 text-sm">{className}</td>
                          <td className="py-3 px-4 text-sm">{metrics.precision?.toFixed(2) || "N/A"}</td>
                          <td className="py-3 px-4 text-sm">{metrics.recall?.toFixed(2) || "N/A"}</td>
                          <td className="py-3 px-4 text-sm">{metrics["f1-score"]?.toFixed(2) || "N/A"}</td>
                          <td className="py-3 px-4 text-sm">{metrics.support || "N/A"}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}

      {/* Regression Metrics */}
      {isRegression && (
        <>
          <div className="grid md:grid-cols-4 gap-4 mb-8">
            {hasMetricData("r2") && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">R² Score</div>
                <div className="text-3xl font-bold text-primary">{(getRegressionMetric("r2") || 0).toFixed(4)}</div>
                <div className="text-xs text-muted-foreground mt-1">Range: [-∞, 1], higher is better</div>
              </Card>
            )}
            {hasMetricData("rmse") && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">RMSE</div>
                <div className="text-3xl font-bold text-accent">{(getRegressionMetric("rmse") || 0).toFixed(4)}</div>
                <div className="text-xs text-muted-foreground mt-1">Root Mean Squared Error</div>
              </Card>
            )}
            {hasMetricData("mae") && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">MAE</div>
                <div className="text-3xl font-bold text-chart-3">{(getRegressionMetric("mae") || 0).toFixed(4)}</div>
                <div className="text-xs text-muted-foreground mt-1">Mean Absolute Error</div>
              </Card>
            )}
            {hasMetricData("mse") && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">MSE</div>
                <div className="text-3xl font-bold text-chart-4">{(getRegressionMetric("mse") || 0).toFixed(4)}</div>
                <div className="text-xs text-muted-foreground mt-1">Mean Squared Error</div>
              </Card>
            )}
          </div>

          {/* Regression Visualization Plots */}
          {results.visualizations && Object.keys(results.visualizations).length > 0 && (
            <div className="space-y-6 mb-8">
              <h3 className="text-xl font-semibold">Regression Visualizations</h3>

              <div className="grid md:grid-cols-2 gap-6">
                {results.visualizations.actual_vs_predicted && (
                  <Card className="glass-card p-4">
                    <h4 className="font-medium mb-4 text-sm">Actual vs Predicted</h4>
                    <img
                      src={`data:image/png;base64,${results.visualizations.actual_vs_predicted}`}
                      alt="Actual vs Predicted"
                      className="w-full rounded"
                    />
                  </Card>
                )}

                {results.visualizations.residuals && (
                  <Card className="glass-card p-4">
                    <h4 className="font-medium mb-4 text-sm">Residuals Plot</h4>
                    <img
                      src={`data:image/png;base64,${results.visualizations.residuals}`}
                      alt="Residuals Plot"
                      className="w-full rounded"
                    />
                  </Card>
                )}

                {results.visualizations.residuals_distribution && (
                  <Card className="glass-card p-4">
                    <h4 className="font-medium mb-4 text-sm">Residuals Distribution</h4>
                    <img
                      src={`data:image/png;base64,${results.visualizations.residuals_distribution}`}
                      alt="Residuals Distribution"
                      className="w-full rounded"
                    />
                  </Card>
                )}

                {results.visualizations.error_distribution && (
                  <Card className="glass-card p-4">
                    <h4 className="font-medium mb-4 text-sm">Error Distribution</h4>
                    <img
                      src={`data:image/png;base64,${results.visualizations.error_distribution}`}
                      alt="Error Distribution"
                      className="w-full rounded"
                    />
                  </Card>
                )}
              </div>
            </div>
          )}
        </>
      )}

      {/* Clustering Metrics */}
      {isClustering && (
        <>
          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
            <Card className="glass-card p-6">
              <div className="text-sm text-muted-foreground mb-1">Silhouette Score</div>
              <div className="text-3xl font-bold text-primary">{(results.silhouette_score || 0).toFixed(4)}</div>
              <div className="text-xs text-muted-foreground mt-2">Range: [-1, 1]</div>
              <div className="text-xs text-chart-1 mt-1">Plus proche de 1 = meilleur</div>
            </Card>

            {results.davies_bouldin_score !== undefined && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">Davies-Bouldin Index</div>
                <div className="text-3xl font-bold text-accent">{results.davies_bouldin_score.toFixed(4)}</div>
                <div className="text-xs text-muted-foreground mt-2">Pas de limite supérieure</div>
                <div className="text-xs text-chart-1 mt-1">Plus proche de 0 = meilleur</div>
              </Card>
            )}

            {results.calinski_harabasz_score !== undefined && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">Calinski-Harabasz</div>
                <div className="text-3xl font-bold text-chart-3">{results.calinski_harabasz_score.toFixed(2)}</div>
                <div className="text-xs text-muted-foreground mt-2">Pas de limite inférieure</div>
                <div className="text-xs text-chart-1 mt-1">Plus élevé = meilleur</div>
              </Card>
            )}

            {results.inertia !== undefined && (
              <Card className="glass-card p-6">
                <div className="text-sm text-muted-foreground mb-1">Inertia</div>
                <div className="text-3xl font-bold text-chart-4">{results.inertia.toFixed(2)}</div>
                <div className="text-xs text-muted-foreground mt-2">Variance intra-cluster</div>
                <div className="text-xs text-chart-1 mt-1">Plus bas = meilleur</div>
              </Card>
            )}
          </div>
        </>
      )}

      {/* Navigation */}
      <div className="flex justify-between items-center">
        <Link href="/app/training">
          <Button variant="outline">Back to Training</Button>
        </Link>
        <Link href="/app/visualization">
          <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group">
            Next: Visualization
            <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
          </Button>
        </Link>
      </div>
    </div>
  )
}
