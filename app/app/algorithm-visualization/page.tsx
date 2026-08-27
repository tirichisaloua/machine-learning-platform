"use client"

import { useState, useEffect } from "react"
import { AlgorithmVisualizer } from "@/components/algorithm-visualizer"
import { KMeansVisualizer } from "@/components/kmeans-visualizer"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"

interface AlgorithmStep {
  step_number: number
  title: string
  description: string
  data: Record<string, any>
  metrics: Record<string, any>
  visual_data: Record<string, any>
}

export default function AlgorithmVisualizationPage() {
  const [selectedAlgorithm, setSelectedAlgorithm] = useState("kmeans")
  const [steps, setSteps] = useState<AlgorithmStep[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Load example K-Means steps
  const loadKMeansSteps = async () => {
    setLoading(true)
    setError(null)
    try {
      // Example data - replace with actual API call
      const mockSteps: AlgorithmStep[] = [
        {
          step_number: 1,
          title: "Algorithm Initialization",
          description: "Initialize K-Means with 3 clusters",
          data: {
            n_clusters: 3,
            max_iterations: 100,
            data_shape: [150, 4],
            random_state: 42,
          },
          metrics: {
            features: 4,
            samples: 150,
          },
          visual_data: {},
        },
        {
          step_number: 2,
          title: "Data Statistics",
          description: "Calculate initial data distribution",
          data: {
            data_shape: [150, 4],
            data_mean: [5.8, 3.0, 3.7, 1.2],
            data_std: [0.8, 0.4, 1.7, 0.8],
            data_min: [4.3, 2.0, 1.0, 0.1],
            data_max: [7.9, 4.4, 6.9, 2.5],
          },
          metrics: {
            mean: 3.4,
            std: 1.1,
            min: 0.1,
            max: 7.9,
          },
          visual_data: {},
        },
        {
          step_number: 3,
          title: "Cluster Initialization",
          description: "Initialize cluster centers randomly",
          data: {},
          metrics: {
            clusters_to_form: 3,
          },
          visual_data: {},
        },
        {
          step_number: 4,
          title: "Final Cluster Assignments",
          description: "Final clusters assigned to each sample",
          data: {
            unique_clusters: [0, 1, 2],
            cluster_distribution: {
              "0": 50,
              "1": 52,
              "2": 48,
            },
          },
          metrics: {
            total_clusters: 3,
            samples: 150,
          },
          visual_data: {},
        },
        {
          step_number: 5,
          title: "Cluster Centers",
          description: "Final centroids for each cluster",
          data: {
            centroids: [
              [6.0, 2.9, 4.5, 1.3],
              [5.0, 3.4, 1.5, 0.2],
              [6.6, 3.0, 5.5, 1.8],
            ],
            n_centroids: 3,
          },
          metrics: {},
          visual_data: {
            centroids: [
              [6.0, 2.9, 4.5, 1.3],
              [5.0, 3.4, 1.5, 0.2],
              [6.6, 3.0, 5.5, 1.8],
            ],
          },
        },
        {
          step_number: 6,
          title: "Clustering Metrics",
          description: "Evaluate cluster quality",
          data: {
            silhouette_score: 0.55,
            davies_bouldin_score: 0.68,
            calinski_harabasz_score: 560.35,
            inertia: 78.85,
            n_iterations: 8,
          },
          metrics: {
            silhouette: 0.55,
            davies_bouldin: 0.68,
            calinski_harabasz: 560.35,
            inertia: 78.85,
          },
          visual_data: {},
        },
        {
          step_number: 7,
          title: "Training Complete",
          description: "K-Means algorithm execution finished",
          data: {
            training_time: 0.025,
            algorithm: "K-Means",
            status: "completed",
          },
          metrics: {
            training_time_seconds: 0.025,
          },
          visual_data: {},
        },
      ]

      setSteps(mockSteps)
    } catch (err) {
      setError("Failed to load algorithm steps")
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadKMeansSteps()
  }, [])

  return (
    <div className="min-h-screen bg-gradient-to-b from-blue-50 to-white p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="space-y-2">
          <h1 className="text-4xl font-bold text-gray-900">Algorithm Step Visualization</h1>
          <p className="text-lg text-gray-600">
            Visualize each step of your machine learning algorithms with interactive navigation
          </p>
        </div>

        {/* Algorithm Selection */}
        <Card>
          <CardHeader>
            <CardTitle>Select Algorithm</CardTitle>
            <CardDescription>Choose an algorithm to visualize its execution steps</CardDescription>
          </CardHeader>
          <CardContent>
            <Tabs value={selectedAlgorithm} onValueChange={setSelectedAlgorithm}>
              <TabsList className="grid w-full grid-cols-3">
                <TabsTrigger value="kmeans">K-Means</TabsTrigger>
                <TabsTrigger value="knn" disabled>
                  KNN (Coming)
                </TabsTrigger>
                <TabsTrigger value="tree" disabled>
                  Decision Tree (Coming)
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </CardContent>
        </Card>

        {/* Error State */}
        {error && (
          <Card className="border-red-200 bg-red-50">
            <CardContent className="pt-6">
              <p className="text-red-700">{error}</p>
            </CardContent>
          </Card>
        )}

        {/* Loading State */}
        {loading && (
          <Card>
            <CardContent className="flex items-center justify-center py-12">
              <div className="space-y-4 text-center">
                <div className="h-8 w-8 bg-blue-600 rounded-full mx-auto animate-pulse" />
                <p className="text-gray-600">Loading algorithm steps...</p>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Visualizer */}
        {!loading && steps.length > 0 && selectedAlgorithm === "kmeans" && (
          <AlgorithmVisualizer
            steps={steps}
            algorithmName="K-Means Clustering"
            renderStepVisualization={(step) => <KMeansVisualizer step={step} stepNumber={step.step_number} />}
            onStepChange={(stepNumber) => {
              console.log(` Navigated to step ${stepNumber}`)
            }}
          />
        )}

        {/* Instructions */}
        <Card className="border-blue-200 bg-blue-50">
          <CardHeader>
            <CardTitle className="text-blue-900">How to Use</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-blue-800 text-sm">
            <p>
              • Use <strong>Previous/Next</strong> buttons to navigate between steps
            </p>
            <p>• Click on step numbers to jump to a specific step</p>
            <p>
              • Click <strong>Auto Play</strong> to automatically advance through steps
            </p>
            <p>• Open the browser console (F12) to see detailed logging for each step</p>
            <p>• Metrics are displayed below each visualization</p>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
