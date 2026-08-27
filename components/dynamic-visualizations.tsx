"use client"

import { useMemo } from "react"
import { Card } from "@/components/ui/card"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { AlertCircle } from "lucide-react"
import { VisualizationManager, type VisualizationConfig } from "@/utils/visualization-manager"
import { ClusteringScatterChart } from "@/components/visualizations/clustering-scatter"
import { ClusteringCentroidsChart } from "@/components/visualizations/clustering-centroids"
import { ClusteringElbowChart } from "@/components/visualizations/clustering-elbow"
import { ClusteringCharts } from "@/components/visualizations/clustering-charts"

interface DynamicVisualizationsProps {
  problemType: string
  availableVisualizations: Record<string, any> // Changed from string to any to support both base64 and JSON data
  modelName?: string
  metrics?: Record<string, any>
}

export function DynamicVisualizations({
  problemType,
  availableVisualizations,
  modelName,
  metrics,
}: DynamicVisualizationsProps) {
  const config: VisualizationConfig = useMemo(
    () => ({
      problem_type: (problemType as any) || "unknown",
      available_visualizations: Object.keys(availableVisualizations || {}),
      model_name: modelName,
      metrics,
    }),
    [problemType, availableVisualizations, modelName, metrics],
  )

  const filteredSpecs = useMemo(() => {
    const specs = VisualizationManager.filterVisualizationsToRender(config)
    VisualizationManager.logVisualizationState(config, specs)
    return specs
  }, [config])

  const isJsonData = (data: any): boolean => {
    if (typeof data === "string") return false // base64 images are strings
    if (Array.isArray(data)) return true // cluster_scatter, centroids_plot are arrays
    if (typeof data === "object" && data !== null) return true // other JSON objects
    return false
  }

  if (!availableVisualizations || Object.keys(availableVisualizations).length === 0) {
    return (
      <Alert variant="destructive">
        <AlertCircle className="h-4 w-4 mr-2" />
        <AlertDescription>
          No visualizations available for this model (Problem Type: {problemType || "unknown"}). Please ensure model
          training completed successfully and generated output data.
        </AlertDescription>
      </Alert>
    )
  }

  if (filteredSpecs.length === 0) {
    return (
      <Alert variant="destructive">
        <AlertCircle className="h-4 w-4 mr-2" />
        <AlertDescription>No suitable visualizations found for problem type: {problemType}</AlertDescription>
      </Alert>
    )
  }

  return (
    <div className="space-y-8">
      {filteredSpecs.map((spec) => {
        const vizData = availableVisualizations[spec.key]

        // Skip if visualization data doesn't exist (optional visualizations)
        if (!vizData && !spec.required) {
          console.log(`- Skipping optional visualization (no data): ${spec.key}`)
          return null
        }

        return (
          <Card key={spec.key} className="glass-card p-6 overflow-hidden">
            <div className="space-y-3 mb-4">
              <h3 className="text-lg font-semibold">{spec.title}</h3>
              <p className="text-sm text-muted-foreground">{spec.description}</p>
            </div>

            {vizData ? (
              <div className="w-full flex justify-center bg-background/50 rounded-lg p-4">
                {isJsonData(vizData) && problemType === "clustering" ? (
                  <>
                    {spec.key === "cluster_scatter" && <ClusteringScatterChart data={vizData} />}
                    {spec.key === "centroids_plot" && <ClusteringCentroidsChart data={vizData} />}
                    {spec.key === "elbow_method" && <ClusteringElbowChart data={vizData} />}
                  </>
                ) : isJsonData(vizData) ? (
                  <ClusteringCharts data={vizData} />
                ) : (
                  // Original base64 image rendering for regression/classification
                  <img
                    src={`data:image/png;base64,${vizData}`}
                    alt={spec.title}
                    className="max-w-full h-auto rounded-lg shadow-lg"
                    onError={(e) => {
                      console.error(`- Failed to load image for ${spec.key}`)
                    }}
                    onLoad={() => {
                      console.log(`- Successfully loaded image: ${spec.key}`)
                    }}
                  />
                )}
              </div>
            ) : (
              <Alert variant="destructive">
                <AlertCircle className="h-4 w-4 mr-2" />
                <AlertDescription>
                  {spec.required ? "Required visualization not available" : "Visualization data not available"}
                </AlertDescription>
              </Alert>
            )}
          </Card>
        )
      })}
    </div>
  )
}
