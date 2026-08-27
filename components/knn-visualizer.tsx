"use client"

import { useMemo } from "react"
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LineChart, Line } from "recharts"

interface AlgorithmStep {
  step_number: number
  title: string
  description: string
  data: Record<string, any>
  metrics: Record<string, any>
  visual_data: Record<string, any>
}

interface KNNVisualizerProps {
  step: AlgorithmStep
  stepNumber: number
}

export function KNNVisualizer({ step, stepNumber }: KNNVisualizerProps) {
  const visualContent = useMemo(() => {
    const { title, data, metrics } = step

    // Step 1: Algorithm Initialization
    if (title === "Algorithm Initialization") {
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-blue-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">K Neighbors</p>
              <p className="text-2xl font-bold text-blue-600">{data.k_neighbors}</p>
            </div>
            <div className="bg-cyan-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Problem Type</p>
              <p className="text-2xl font-bold text-cyan-600 capitalize">{data.problem_type}</p>
            </div>
            <div className="bg-purple-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Training Samples</p>
              <p className="text-2xl font-bold text-purple-600">{metrics.training_samples}</p>
            </div>
            <div className="bg-green-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Features</p>
              <p className="text-2xl font-bold text-green-600">{metrics.features}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 2: Training Data Statistics
    if (title === "Training Data Statistics") {
      const statsData = [
        { name: "Mean", value: metrics.mean || 0 },
        { name: "Std Dev", value: metrics.std || 0 },
      ]

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={statsData}>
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

    // Step 3: Model Training Complete
    if (title === "Model Training Complete") {
      return (
        <div className="space-y-4">
          <div className="bg-green-50 p-6 rounded-lg text-center">
            <div className="text-4xl mb-2">✓</div>
            <p className="text-lg font-bold text-green-700">Model Trained Successfully</p>
            <p className="text-sm text-green-600 mt-2">KNN with k={data.k_neighbors} neighbors</p>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <div className="p-3 bg-blue-50 rounded">
              <p className="text-xs text-gray-600">Training Samples</p>
              <p className="text-lg font-bold">{data.training_samples}</p>
            </div>
            <div className="p-3 bg-purple-50 rounded">
              <p className="text-xs text-gray-600">K Neighbors</p>
              <p className="text-lg font-bold">{data.k_neighbors}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 4: Training Predictions
    if (title === "Training Set Predictions") {
      const metricsArray = Object.entries(metrics).map(([key, value]) => ({
        name: key.replace(/_/g, " "),
        value: typeof value === "number" ? value : 0,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={metricsArray}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" angle={-45} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#10b981" />
            </BarChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600">
            Total Predictions: <span className="font-bold">{data.predictions_count}</span>
          </p>
        </div>
      )
    }

    // Step 5: Test Set Predictions
    if (title === "Test Set Predictions") {
      const metricsArray = Object.entries(metrics).map(([key, value]) => ({
        name: key.replace(/_/g, " "),
        value: typeof value === "number" ? value : 0,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={metricsArray}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" angle={-45} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#f59e0b" />
            </BarChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600">
            Test Samples Evaluated: <span className="font-bold">{data.predictions_count}</span>
          </p>
        </div>
      )
    }

    // Step 6: Classification/Regression Metrics
    if (title.includes("Metrics")) {
      const metricsArray = Object.entries(metrics).map(([key, value]) => ({
        name: key.replace(/_/g, " "),
        value: typeof value === "number" ? Number.parseFloat(value.toFixed(3)) : 0,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={metricsArray}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" angle={-45} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="value" stroke="#8b5cf6" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-2 text-sm">
            {Object.entries(metrics).map(([key, value]) => (
              <div key={key} className="p-2 bg-purple-50 rounded">
                <p className="text-xs text-gray-600">{key.replace(/_/g, " ")}</p>
                <p className="font-bold">{typeof value === "number" ? value.toFixed(3) : value}</p>
              </div>
            ))}
          </div>
        </div>
      )
    }

    // Step 7: Training Complete
    if (title === "Training Complete") {
      return (
        <div className="flex flex-col items-center justify-center py-12 space-y-4">
          <div className="text-6xl">✓</div>
          <p className="text-xl font-bold text-green-600">KNN Training Complete</p>
          <p className="text-gray-600">Training completed in {metrics.total_time_seconds?.toFixed(3)}s</p>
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
