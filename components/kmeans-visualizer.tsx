"use client"

import { useMemo } from "react"
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  Cell,
} from "recharts"

interface AlgorithmStep {
  step_number: number
  title: string
  description: string
  data: Record<string, any>
  metrics: Record<string, any>
  visual_data: Record<string, any>
}

interface KMeansVisualizerProps {
  step: AlgorithmStep
  stepNumber: number
}

const COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899"]

export function KMeansVisualizer({ step, stepNumber }: KMeansVisualizerProps) {
  const visualContent = useMemo(() => {
    const { title, data, metrics } = step

    // Step 1: Algorithm Initialization
    if (title === "Algorithm Initialization") {
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-blue-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Number of Clusters</p>
              <p className="text-2xl font-bold text-blue-600">{data.n_clusters}</p>
            </div>
            <div className="bg-cyan-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Data Samples</p>
              <p className="text-2xl font-bold text-cyan-600">{data.data_shape?.[0]}</p>
            </div>
            <div className="bg-purple-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Features</p>
              <p className="text-2xl font-bold text-purple-600">{data.data_shape?.[1]}</p>
            </div>
            <div className="bg-green-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Max Iterations</p>
              <p className="text-2xl font-bold text-green-600">{data.max_iterations}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 2: Data Statistics
    if (title === "Data Statistics") {
      const chartData = [
        { name: "Mean", value: metrics.mean || 0 },
        { name: "Std Dev", value: metrics.std || 0 },
      ]

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#3b82f6" />
            </BarChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-4">
            <div className="text-center p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-600">Min Value</p>
              <p className="text-lg font-bold">{metrics.min?.toFixed(2)}</p>
            </div>
            <div className="text-center p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-600">Max Value</p>
              <p className="text-lg font-bold">{metrics.max?.toFixed(2)}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 4: Cluster Distribution
    if (title === "Final Cluster Assignments") {
      const distribution = data.cluster_distribution || {}
      const chartData = Object.entries(distribution).map(([cluster, count]) => ({
        cluster: `Cluster ${cluster}`,
        samples: count as number,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="cluster" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="samples" fill="#10b981">
                {chartData.map((_, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600">
            Total Clusters: <span className="font-bold">{Object.keys(distribution).length}</span>
          </p>
        </div>
      )
    }

    // Step 5: Cluster Centers
    if (title === "Cluster Centers") {
      const centroids = data.centroids || []
      const chartData = centroids.map((centroid: number[], idx: number) => ({
        cluster: `C${idx}`,
        value: centroid[0] || 0,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="cluster" />
              <YAxis />
              <Tooltip />
              <Scatter name="Centroids" data={chartData} fill="#f59e0b">
                {chartData.map((_, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600">{data.n_centroids} centroids computed</p>
        </div>
      )
    }

    // Step 6: Clustering Metrics
    if (title === "Clustering Metrics") {
      const metricsData = [
        { name: "Silhouette", value: metrics.silhouette || 0 },
        { name: "Davies-Bouldin", value: Math.abs(metrics.davies_bouldin || 0) },
        { name: "Calinski-Harabasz", value: (metrics.calinski_harabasz || 0) / 100 },
      ]

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={metricsData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#8b5cf6" />
            </BarChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-2 text-sm">
            <div className="p-2 bg-blue-50 rounded">
              <p className="text-xs text-gray-600">Iterations</p>
              <p className="font-bold">{data.n_iterations}</p>
            </div>
            <div className="p-2 bg-red-50 rounded">
              <p className="text-xs text-gray-600">Inertia</p>
              <p className="font-bold">{metrics.inertia?.toFixed(2)}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 7: Training Complete
    if (title === "Training Complete") {
      return (
        <div className="flex flex-col items-center justify-center py-12 space-y-4">
          <div className="text-6xl">✓</div>
          <p className="text-xl font-bold text-green-600">Algorithm Complete</p>
          <p className="text-gray-600">Training completed in {metrics.training_time_seconds?.toFixed(2)}s</p>
        </div>
      )
    }

    return (
      <div className="text-gray-600">
        <p>No visualization for this step</p>
      </div>
    )
  }, [step])

  return visualContent
}
