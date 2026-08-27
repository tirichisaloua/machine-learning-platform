"use client"

import { useState, useEffect } from "react"
import { useRouter } from "next/navigation"
import Link from "next/link"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Input } from "@/components/ui/input"
import { Brain, ArrowRight, Loader2, CheckCircle2, AlertCircle } from "lucide-react"
import { selectModel, getDatasetInfo } from "@/lib/api-client"

const models = [
  {
    name: "Linear Regression (Simple)",
    value: "linear_regression_simple",
    type: "regression",
    description: "Simple linear relationships with one feature",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Linear Regression (Multiple)",
    value: "linear_regression_multiple",
    type: "regression",
    description: "Linear relationships with multiple features",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Polynomial Regression",
    value: "polynomial_regression",
    type: "regression",
    description: "Non-linear relationships with polynomial features (degree 2)",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "K-Nearest Neighbors",
    value: "knn_regressor",
    type: "regression",
    description: "Instance-based learning using k nearest neighbors for regression",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Support Vector Regression",
    value: "svr",
    type: "regression",
    description: "High-dimensional regression with kernel methods",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Decision Tree Regression",
    value: "decision_tree_regressor",
    type: "regression",
    description: "Tree-based regression with interpretable decision rules",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Random Forest Regression",
    value: "random_forest_regressor",
    type: "regression",
    description: "Ensemble of decision trees for robust regression predictions",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Neural Network Regression",
    value: "mlp_regressor",
    type: "regression",
    description: "Multi-layer perceptron for complex non-linear regression tasks",
    badge: "Regression",
    badgeColor: "bg-primary/10 text-primary border-primary/20",
  },
  {
    name: "Logistic Regression",
    value: "logistic_regression",
    type: "classification",
    description: "Binary and multi-class classification",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "Decision Tree",
    value: "decision_tree",
    type: "classification",
    description: "Tree-based classification and regression",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "Random Forest",
    value: "random_forest",
    type: "classification",
    description: "Ensemble of decision trees for better accuracy",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "Support Vector Machine",
    value: "svm",
    type: "classification",
    description: "High-dimensional classification with kernel tricks",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "K-Nearest Neighbors",
    value: "knn",
    type: "classification",
    description: "Instance-based learning algorithm",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "Naive Bayes",
    value: "naive_bayes",
    type: "classification",
    description: "Probabilistic classifier based on Bayes theorem",
    badge: "Classification",
    badgeColor: "bg-accent/10 text-accent border-accent/20",
  },
  {
    name: "K-Means Clustering",
    value: "kmeans",
    type: "clustering",
    description: "Partition data into K distinct clusters",
    badge: "Clustering",
    badgeColor: "bg-chart-3/10 text-chart-3 border-chart-3/20",
  },
  {
    name: "Neural Network",
    value: "neural_network",
    type: "classification",
    description: "Multi-layer perceptron for complex patterns",
    badge: "Deep Learning",
    badgeColor: "bg-chart-4/10 text-chart-4 border-chart-4/20",
  },
]

export default function ModelSelectionPage() {
  const router = useRouter()
  const [selectedModel, setSelectedModel] = useState<string | null>(null)
  const [problemType, setProblemType] = useState<string>("classification")
  const [targetColumn, setTargetColumn] = useState<string>("")
  const [nClusters, setNClusters] = useState<number>(3)
  const [loading, setLoading] = useState(false)
  const [success, setSuccess] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [availableColumns, setAvailableColumns] = useState<string[]>([])
  const [loadingColumns, setLoadingColumns] = useState(true)
  const [columnTypes, setColumnTypes] = useState<Record<string, string>>({})
  const [validationWarning, setValidationWarning] = useState<string | null>(null)

  useEffect(() => {
    const fetchColumns = async () => {
      try {
        console.log("- Fetching dataset info for columns...")
        const data = await getDatasetInfo()
        console.log("- Dataset columns:", data.columns)
        console.log("- Dataset dtypes:", data.dtypes)
        setAvailableColumns(data.columns || [])
        setColumnTypes(data.dtypes || {})
      } catch (err) {
        console.error("- Failed to load columns:", err)
        setError("Failed to load dataset columns")
      } finally {
        setLoadingColumns(false)
      }
    }

    fetchColumns()
  }, [])

  useEffect(() => {
    if (targetColumn && columnTypes[targetColumn]) {
      const columnType = columnTypes[targetColumn]
      const isNumeric = columnType.includes("int") || columnType.includes("float")

      if (problemType === "classification" && isNumeric) {
        setValidationWarning(
          `⚠️ Warning: "${targetColumn}" appears to be a numeric column (${columnType}). Consider using Regression instead of Classification for continuous values.`,
        )
      } else if (problemType === "regression" && !isNumeric) {
        setValidationWarning(
          `⚠️ Warning: "${targetColumn}" appears to be a categorical column (${columnType}). Consider using Classification instead of Regression.`,
        )
      } else {
        setValidationWarning(null)
      }
    } else {
      setValidationWarning(null)
    }
  }, [targetColumn, problemType, columnTypes])

  const handleSelectModel = (modelValue: string, type: string) => {
    setSelectedModel(modelValue)
    setProblemType(type)
  }

  const handleSubmit = async () => {
    if (!selectedModel) {
      setError("Please select a model")
      return
    }

    if (problemType !== "clustering" && !targetColumn) {
      setError("Please select a target column")
      return
    }

    setLoading(true)
    setError(null)
    setSuccess(false)

    try {
      console.log("- Submitting model selection:", {
        problem_type: problemType,
        model_name: selectedModel,
        target_column: problemType !== "clustering" ? targetColumn : undefined,
        n_clusters: problemType === "clustering" ? nClusters : undefined,
      })

      const data = await selectModel({
        problem_type: problemType,
        model_name: selectedModel,
        target_column: problemType !== "clustering" ? targetColumn : undefined,
        n_clusters: problemType === "clustering" ? nClusters : undefined,
      })

      console.log("- Model selection response:", data)

      if (data.success) {
        setSuccess(true)
        setTimeout(() => {
          router.push("/app/training")
        }, 1500)
      } else {
        setError(data.message || "Model selection failed")
      }
    } catch (err) {
      console.error("- Model selection error:", err)
      setError(err instanceof Error ? err.message : "Model selection failed")
    } finally {
      setLoading(false)
    }
  }

  const filteredModels = models.filter((m) => m.type === problemType)

  return (
    <div className="container mx-auto px-6 py-8 max-w-6xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Model Selection</h1>
        <p className="text-muted-foreground">Choose the machine learning algorithm for your task</p>
      </div>

      {error && (
        <Card className="glass-card p-4 mb-6 border-destructive/50 bg-destructive/5">
          <div className="flex items-center gap-3 text-destructive">
            <AlertCircle className="h-5 w-5" />
            <p className="text-sm">{error}</p>
          </div>
        </Card>
      )}

      {success && (
        <Card className="glass-card p-4 mb-6 border-chart-3/50 bg-chart-3/5">
          <div className="flex items-center gap-3 text-chart-3">
            <CheckCircle2 className="h-5 w-5" />
            <p className="text-sm">Model selected successfully! Redirecting...</p>
          </div>
        </Card>
      )}

      {validationWarning && (
        <Card className="glass-card p-4 mb-6 border-yellow-500/50 bg-yellow-500/5">
          <div className="flex items-start gap-3 text-yellow-600 dark:text-yellow-400">
            <AlertCircle className="h-5 w-5 mt-0.5 flex-shrink-0" />
            <p className="text-sm leading-relaxed">{validationWarning}</p>
          </div>
        </Card>
      )}

      <Card className="glass-card p-6 mb-6">
        <div className="grid md:grid-cols-2 gap-6">
          <div>
            <Label htmlFor="problem-type" className="text-sm mb-2 block">
              Problem Type
            </Label>
            <Select value={problemType} onValueChange={setProblemType}>
              <SelectTrigger id="problem-type" className="bg-background/50">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="classification">Classification</SelectItem>
                <SelectItem value="regression">Regression</SelectItem>
                <SelectItem value="clustering">Clustering</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {problemType !== "clustering" && (
            <div>
              <Label htmlFor="target-column" className="text-sm mb-2 block">
                Target Column
                {targetColumn && columnTypes[targetColumn] && (
                  <span className="ml-2 text-xs text-muted-foreground">({columnTypes[targetColumn]})</span>
                )}
              </Label>
              <Select value={targetColumn} onValueChange={setTargetColumn} disabled={loadingColumns}>
                <SelectTrigger id="target-column" className="bg-background/50">
                  <SelectValue placeholder={loadingColumns ? "Loading columns..." : "Select target column"} />
                </SelectTrigger>
                <SelectContent>
                  {availableColumns.map((col) => (
                    <SelectItem key={col} value={col}>
                      {col}
                      {columnTypes[col] && (
                        <span className="ml-2 text-xs text-muted-foreground">({columnTypes[col]})</span>
                      )}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}

          {problemType === "clustering" && selectedModel === "kmeans" && (
            <div>
              <Label htmlFor="n-clusters" className="text-sm mb-2 block">
                Number of Clusters (k)
              </Label>
              <Input
                id="n-clusters"
                type="number"
                min={2}
                max={100}
                value={nClusters}
                onChange={(e) => setNClusters(Math.max(2, Number.parseInt(e.target.value) || 3))}
                className="bg-background/50"
                placeholder="Enter number of clusters"
              />
              <p className="text-xs text-muted-foreground mt-1">Choose between 2 and 100 clusters</p>
            </div>
          )}
        </div>
      </Card>

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6 mb-8">
        {filteredModels.map((model) => (
          <Card
            key={model.value}
            className={`glass-card p-6 hover:border-primary/30 transition-all group cursor-pointer ${
              selectedModel === model.value ? "border-primary bg-primary/5" : ""
            }`}
            onClick={() => handleSelectModel(model.value, model.type)}
          >
            <div className="space-y-4">
              <div className="flex items-start justify-between">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 border border-primary/20 group-hover:bg-primary/20 transition-colors">
                  <Brain className="h-5 w-5 text-primary" />
                </div>
                <span className={`px-2 py-1 text-xs font-medium rounded-full border ${model.badgeColor}`}>
                  {model.badge}
                </span>
              </div>
              <div>
                <h3 className="font-semibold mb-2 group-hover:text-primary transition-colors">{model.name}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">{model.description}</p>
              </div>
              {selectedModel === model.value && (
                <div className="flex items-center gap-2 text-primary text-sm font-medium">
                  <CheckCircle2 className="h-4 w-4" />
                  Selected
                </div>
              )}
            </div>
          </Card>
        ))}
      </div>

      <div className="flex justify-between">
        <Link href="/app/preprocessing">
          <Button variant="outline" className="bg-transparent">
            Back to Preprocessing
          </Button>
        </Link>
        <Button
          onClick={handleSubmit}
          disabled={loading || !selectedModel || (problemType !== "clustering" && !targetColumn)}
          className="bg-primary hover:bg-primary/90 text-primary-foreground group"
        >
          {loading ? (
            <>
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Submitting...
            </>
          ) : (
            <>
              Next: Training
              <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
            </>
          )}
        </Button>
      </div>
    </div>
  )
}
