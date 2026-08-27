import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import Link from "next/link"
import { Brain, ArrowRight } from "lucide-react"

const modelCategories = [
{
  category: "Regression Models",
  description: "Predict continuous numerical values",
  models: [
    {
      name: "Linear Regression",
      description: "Simple linear relationships between variables with fast training",
      complexity: "Low",
    },
    {
      name: "Polynomial Regression",
      description: "Non-linear relationships using polynomial features",
      complexity: "Medium",
    },
    {
      name: "Linear Regression (Multiple)",
      description: "Linear relationships with multiple features",
      complexity: "Low",
    },
    {
      name: "K-Nearest Neighbors",
      description: "Instance-based learning using k nearest neighbors for regression",
      complexity: "Medium",
    },
    {
      name: "Support Vector Regression",
      description: "High-dimensional regression with kernel methods",
      complexity: "High",
    },
    {
      name: "Decision Tree Regression",
      description: "Tree-based regression with interpretable decision rules",
      complexity: "Medium",
    },
    {
      name: "Random Forest Regression",
      description: "Ensemble of decision trees for robust regression predictions",
      complexity: "High",
    },
  ],
},
  {
    category: "Classification Models",
    description: "Categorize data into predefined classes",
    models: [
      {
        name: "Logistic Regression",
        description: "Binary and multi-class classification with probability outputs",
        complexity: "Low",
      },
      {
        name: "Decision Trees",
        description: "Tree-based decisions with interpretable rules",
        complexity: "Medium",
      },
      {
        name: "Random Forest",
        description: "Ensemble of decision trees for higher accuracy",
        complexity: "Medium",
      },

    
      {
        name: "Support Vector Machine",
        description: "High-dimensional classification with kernel methods",
        complexity: "High",
      },
      {
        name: "K-Nearest Neighbors",
        description: "Instance-based learning with distance metrics",
        complexity: "Low",
      },
      {
        name: "Naive Bayes",
        description: "Probabilistic classifier based on Bayes theorem",
        complexity: "Low",
      },
    ],
  },
  {
    category: "Clustering Models",
    description: "Group similar data points without labels",
    models: [
      {
        name: "K-Means",
        description: "Partition data into K distinct clusters",
        complexity: "Low",
      },
   
    ],
  },
  {
    category: "Neural Networks",
    description: "Deep learning for complex pattern recognition",
    models: [
    
    ],
  },
]

export default function ModelsPage() {
  return (
    <div className="min-h-screen">
      <Navbar />
      <main className="pt-24 pb-16 px-4">
        <div className="container mx-auto max-w-6xl">
          <div className="text-center space-y-4 mb-16">
            <h1 className="text-4xl md:text-5xl font-bold">
              Machine Learning{" "}
              <span className="bg-clip-text text-transparent bg-gradient-to-r from-primary to-accent">Models</span>
            </h1>
            <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
              Explore our comprehensive collection of machine learning algorithms
            </p>
          </div>

          <div className="space-y-12">
            {modelCategories.map((category) => (
              <div key={category.category}>
                <div className="mb-6">
                  <h2 className="text-2xl font-bold mb-2">{category.category}</h2>
                  <p className="text-muted-foreground">{category.description}</p>
                </div>

                <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
                  {category.models.map((model) => (
                    <Card key={model.name} className="glass-card p-6 group hover:border-primary/30 transition-all">
                      <div className="space-y-4">
                        <div className="flex items-start justify-between">
                          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 border border-primary/20 group-hover:bg-primary/20 transition-colors">
                            <Brain className="h-5 w-5 text-primary" />
                          </div>
                          <span
                            className={`px-2 py-1 text-xs font-medium rounded-full ${
                              model.complexity === "Low"
                                ? "bg-chart-3/10 text-chart-3 border border-chart-3/20"
                                : model.complexity === "Medium"
                                  ? "bg-chart-5/10 text-chart-5 border border-chart-5/20"
                                  : "bg-destructive/10 text-destructive border border-destructive/20"
                            }`}
                          >
                            {model.complexity}
                          </span>
                        </div>
                        <div>
                          <h3 className="font-semibold mb-2 group-hover:text-primary transition-colors">
                            {model.name}
                          </h3>
                          <p className="text-sm text-muted-foreground leading-relaxed">{model.description}</p>
                        </div>
                      </div>
                    </Card>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <Card className="glass-card p-8 mt-16 text-center">
            <h2 className="text-2xl font-bold mb-4">Ready to Start?</h2>
            <p className="text-muted-foreground mb-6 max-w-2xl mx-auto">
              Choose from our wide range of machine learning models and start analyzing your data today
            </p>
            <Link href="/app/import">
              <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group">
                Get Started
                <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
              </Button>
            </Link>
          </Card>
        </div>
      </main>
      <Footer />
    </div>
  )
}
