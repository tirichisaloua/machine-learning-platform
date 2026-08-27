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
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
} from "recharts"

interface AlgorithmStep {
  step_number: number
  title: string
  description: string
  data: Record<string, any>
  metrics: Record<string, any>
  visual_data: Record<string, any>
}

interface DecisionTreeVisualizerProps {
  step: AlgorithmStep
  stepNumber: number
}

const COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6"]

export function DecisionTreeVisualizer({ step, stepNumber }: DecisionTreeVisualizerProps) {
  const visualContent = useMemo(() => {
    const { title, data, metrics } = step

    // Step 1: Algorithm Initialization
    if (title === "Algorithm Initialization") {
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-blue-50 p-4 rounded-lg">
              <p className="text-sm font-medium text-gray-600">Max Depth</p>
              <p className="text-2xl font-bold text-blue-600">{data.max_depth}</p>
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

    // Step 2: Training Data Analysis
    if (title === "Training Data Analysis") {
      const distribution = data.target_distribution || {}
      const chartData = Object.entries(distribution).map(([target, count]) => ({
        name: `Class ${target}`,
        value: count as number,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie data={chartData} cx="50%" cy="50%" labelLine={false} label dataKey="value">
                {chartData.map((_, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
          <div className="text-center">
            <p className="text-sm text-gray-600">
              Unique Classes: <span className="font-bold">{Object.keys(distribution).length}</span>
            </p>
          </div>
        </div>
      )
    }

    // Step 3: Tree Construction Complete
    if (title === "Tree Construction Complete") {
      const treeStats = [
        { name: "Tree Depth", value: metrics.tree_depth },
        { name: "Total Nodes", value: metrics.nodes },
        { name: "Leaf Nodes", value: metrics.leaves },
      ]

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={treeStats}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#3b82f6" />
            </BarChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-3 gap-4">
            <div className="text-center p-3 bg-blue-50 rounded">
              <p className="text-xs text-gray-600">Tree Depth</p>
              <p className="text-2xl font-bold text-blue-600">{metrics.tree_depth}</p>
            </div>
            <div className="text-center p-3 bg-green-50 rounded">
              <p className="text-xs text-gray-600">Nodes</p>
              <p className="text-2xl font-bold text-green-600">{metrics.nodes}</p>
            </div>
            <div className="text-center p-3 bg-purple-50 rounded">
              <p className="text-xs text-gray-600">Leaves</p>
              <p className="text-2xl font-bold text-purple-600">{metrics.leaves}</p>
            </div>
          </div>
        </div>
      )
    }

    // Step 4: Feature Importance Analysis
    if (title === "Feature Importance Analysis") {
      const importances = data.feature_importance || []
      const chartData = importances
        .map((imp: number, idx: number) => ({
          name: `Feature ${idx}`,
          value: Number.parseFloat((imp * 100).toFixed(2)),
        }))
        .filter((item: any) => item.value > 0)
        .sort((a: any, b: any) => b.value - a.value)
        .slice(0, 8)

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={chartData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis dataKey="name" type="category" width={100} />
              <Tooltip />
              <Bar dataKey="value" fill="#f59e0b" />
            </BarChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600">
            Important Features &gt;0.05: <span className="font-bold">{metrics.important_features}</span>
          </p>
        </div>
      )
    }

    // Step 5-6: Training/Test Evaluation
    if (title.includes("Evaluation")) {
      const metricsArray = Object.entries(metrics).map(([key, value]) => ({
        name: key.replace(/_/g, " "),
        value: typeof value === "number" ? Number.parseFloat(value.toFixed(3)) : 0,
      }))

      return (
        <div className="space-y-4">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={metricsArray}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="value" stroke="#8b5cf6" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-2 text-sm">
            {Object.entries(metrics).map(([key, value]) => (
              <div key={key} className="p-2 bg-blue-50 rounded">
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
          <p className="text-xl font-bold text-green-600">Decision Tree Training Complete</p>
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
