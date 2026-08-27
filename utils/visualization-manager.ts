/**
 * Visualization Manager
 * Dynamically manages visualizations based on problem type and available data
 */

export type ProblemType = "regression" | "classification" | "clustering" | "unknown"

export interface VisualizationConfig {
  problem_type: ProblemType
  available_visualizations: string[]
  model_name?: string
  metrics?: Record<string, any>
}

export interface VisualizationSpec {
  key: string
  title: string
  description: string
  required: boolean // If false, only render if data exists
  component: string // Component name to render
}

export class VisualizationManager {
  /**
   * Get visualization specs for a problem type
   * Defines which visualizations should be rendered for each problem type
   */
  static getVisualizationSpecs(problemType: ProblemType): VisualizationSpec[] {
    const specs: Record<ProblemType, VisualizationSpec[]> = {
      regression: [
        {
          key: "actual_vs_predicted",
          title: "Actual vs Predicted",
          description: "Scatter plot of actual vs predicted values",
          required: true,
          component: "RegressionActualVsPredicted",
        },
        {
          key: "residuals",
          title: "Residuals Plot",
          description: "Distribution of prediction errors",
          required: false,
          component: "RegressionResiduals",
        },
        {
          key: "residuals_distribution",
          title: "Residuals Distribution",
          description: "Histogram of residuals",
          required: false,
          component: "RegressionResidualsDistribution",
        },
        {
          key: "error_distribution",
          title: "Error Distribution",
          description: "Distribution of prediction errors",
          required: false,
          component: "RegressionErrorDistribution",
        },
      ],
      classification: [
        {
          key: "confusion_matrix",
          title: "Confusion Matrix",
          description: "True positives, false positives, etc.",
          required: true,
          component: "ClassificationConfusionMatrix",
        },
        {
          key: "metrics_comparison",
          title: "Metrics Comparison",
          description: "Accuracy, Precision, Recall, F1-Score",
          required: true,
          component: "ClassificationMetrics",
        },
        {
          key: "roc_curve",
          title: "ROC Curve",
          description: "Receiver Operating Characteristic",
          required: false,
          component: "ClassificationROC",
        },
        {
          key: "precision_recall_curve",
          title: "Precision-Recall Curve",
          description: "Trade-off between precision and recall",
          required: false,
          component: "ClassificationPrecisionRecall",
        },
      ],
      clustering: [
        {
          key: "cluster_scatter",
          title: "Cluster Scatter Plot",
          description: "Data points colored by cluster assignment",
          required: true,
          component: "ClusteringScatter",
        },
        {
          key: "centroids_plot",
          title: "Centroids Plot",
          description: "Cluster centers visualization",
          required: false,
          component: "ClusteringCentroids",
        },
        {
          key: "elbow_method",
          title: "Elbow Method",
          description: "Inertia values for different cluster counts",
          required: false,
          component: "ClusteringElbow",
        },
      ],
      unknown: [],
    }

    return specs[problemType] || []
  }

  /**
   * Filter visualizations to render
   * Improved to be more tolerant of missing data while tracking requirements
   */
  static filterVisualizationsToRender(config: VisualizationConfig): VisualizationSpec[] {
    const specs = this.getVisualizationSpecs(config.problem_type)
    const available = config.available_visualizations || []

    console.log("- Visualization Manager - Available visualizations:", available)
    console.log("- Visualization Manager - Specs for", config.problem_type, ":", specs)

    const filtered = specs.filter((spec) => {
      const exists = available.includes(spec.key)

      if (!exists && spec.required === false) {
        console.log(`- Skipping optional visualization (not available): ${spec.key}`)
        return false
      }

      return true
    })

    specs.forEach((spec) => {
      if (spec.required && !available.includes(spec.key)) {
        console.warn(`- ⚠️ Required visualization missing: ${spec.key} (will show placeholder)`)
      }
    })

    return filtered
  }

  /**
   * Check if visualization data has required keys for clustering
   * Added helper to validate clustering visualization contract
   */
  static isClusteringDataValid(visualizationData: Record<string, any>): boolean {
    if (!visualizationData) {
      console.warn("- Visualization data is empty")
      return false
    }

    // Check if we have at least one of the required clustering visualizations
    const hasScatterData =
      Array.isArray(visualizationData.cluster_scatter) && visualizationData.cluster_scatter.length > 0

    const hasEllbowData = Array.isArray(visualizationData.elbow_method) && visualizationData.elbow_method.length > 0

    console.log("- Clustering data validation:")
    console.log(`  - Has scatter data: ${hasScatterData}`)
    console.log(`  - Has elbow data: ${hasEllbowData}`)
    console.log(`  - Data keys: ${Object.keys(visualizationData).join(", ")}`)

    return hasScatterData || hasEllbowData
  }

  /**
   * Log visualization state for debugging
   * Enhanced logging to capture full state once
   */
  static logVisualizationState(
    config: VisualizationConfig,
    filteredSpecs: VisualizationSpec[],
    visualizationData?: Record<string, any>,
  ): void {
    console.log("- === VISUALIZATION STATE ===")
    console.log("- Problem Type:", config.problem_type)
    console.log("- Model Name:", config.model_name)
    console.log("- Total Specs:", this.getVisualizationSpecs(config.problem_type).length)
    console.log("- Filtered Specs to Render:", filteredSpecs.length)
    console.log(
      "- Filtered Spec Keys:",
      filteredSpecs.map((s) => s.key),
    )
    console.log("- Available Visualizations:", config.available_visualizations)

    if (visualizationData) {
      console.log("- Visualization Data Keys:", Object.keys(visualizationData))
      console.log("- Data Structure Summary:")
      Object.entries(visualizationData).forEach(([key, value]) => {
        if (Array.isArray(value)) {
          console.log(`  - ${key}: array with ${value.length} items`)
        } else if (typeof value === "object" && value !== null) {
          console.log(`  - ${key}: object with keys ${Object.keys(value).join(", ")}`)
        } else {
          console.log(`  - ${key}: ${typeof value}`)
        }
      })
    }

    console.log("- ===========================")
  }
}
