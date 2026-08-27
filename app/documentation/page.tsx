import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { Card } from "@/components/ui/card"
import { Brain, Target, Layers, Network } from "lucide-react"

const sections = [
  {
    id: "regression",
    icon: Brain,
    title: "Regression",
    description: "Predict continuous values based on input features",
    content: `Regression is a supervised learning technique used to predict continuous numerical values. It establishes relationships between independent variables (features) and a dependent variable (target).`,
    algorithms: ["Linear Regression simple and multiple", "Polynomial Regression", "K-Nearest Neighbors", "Support Vector Regression SVR", "Decision Tree Regression","Random Forest Regression", "Neural Network Regression"],
    useCase: "Predicting house prices, stock prices, temperature, or any continuous outcome.",
  },



  {
    id: "classification",
    icon: Target,
    title: "Classification",
    description: "Categorize data into predefined classes",
    content: `Classification is a supervised learning method that assigns input data to specific categories or classes. It's used when the output variable is categorical rather than continuous.`,
    algorithms: ["Logistic Regression", "Decision Trees", "Random Forest", "SVM", "KNN", "Naive Bayes"],
    useCase: "Email spam detection, disease diagnosis, image recognition, sentiment analysis.",
  },

  {
    id: "clustering",
    icon: Layers,
    title: "Clustering",
    description: "Group similar data points together",
    content: `Clustering is an unsupervised learning technique that groups similar data points together without predefined labels. It discovers hidden patterns and structures in data.`,
    algorithms: ["K-Means"],
    useCase: "Customer segmentation, document grouping, anomaly detection, image segmentation.",
  },
 
 
]

export default function DocumentationPage() {
  return (
    <div className="min-h-screen">
      <Navbar />
      <main className="pt-24 pb-16 px-4">
        <div className="container mx-auto max-w-5xl">
          <div className="text-center space-y-4 mb-16">
            <h1 className="text-4xl md:text-5xl font-bold">
              Machine Learning{" "}
              <span className="bg-clip-text text-transparent bg-gradient-to-r from-primary to-accent">
                Documentation
              </span>
            </h1>
            <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
              Learn about different machine learning techniques and how to apply them to your data
            </p>
          </div>

          <div className="space-y-12">
            {sections.map((section) => {
              const Icon = section.icon
              return (
                <Card key={section.id} id={section.id} className="glass-card p-8 scroll-mt-24">
                  <div className="flex items-start gap-4 mb-6">
                    <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-primary/10 border border-primary/20">
                      <Icon className="h-6 w-6 text-primary" />
                    </div>
                    <div className="flex-1">
                      <h2 className="text-2xl font-bold mb-2">{section.title}</h2>
                      <p className="text-muted-foreground">{section.description}</p>
                    </div>
                  </div>

                  <div className="space-y-6">
                    <div>
                      <h3 className="text-lg font-semibold mb-2">Overview</h3>
                      <p className="text-muted-foreground leading-relaxed">{section.content}</p>
                    </div>

                    <div>
                      <h3 className="text-lg font-semibold mb-3">Available Algorithms</h3>
                      <div className="grid sm:grid-cols-2 gap-3">
                        {section.algorithms.map((algo) => (
                          <div
                            key={algo}
                            className="px-4 py-3 rounded-lg bg-muted/30 border border-border hover:border-primary/30 transition-colors"
                          >
                            <span className="text-sm font-medium">{algo}</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="glass-card p-4 rounded-lg border-l-4 border-primary">
                      <div className="text-sm font-medium mb-1">Common Use Case</div>
                      <p className="text-sm text-muted-foreground">{section.useCase}</p>
                    </div>
                  </div>
                </Card>
              )
            })}
          </div>

          {/* Getting Started Section */}
          <Card className="glass-card p-8 mt-12">
            <h2 className="text-2xl font-bold mb-4">Getting Started</h2>
            <div className="space-y-4 text-muted-foreground">
              <p className="leading-relaxed">
                To begin your machine learning journey on our platform, follow these simple steps:
              </p>
              <ol className="list-decimal list-inside space-y-2 ml-2">
                <li>Import your dataset (CSV format recommended or .xls, .xlsx)</li>
                <li>Explore and understand your data structure</li>
                <li>Preprocess your data (handle missing values, normalize features)</li>
                <li>Select an appropriate machine learning model</li>
                <li>Train your model with optimized hyperparameters</li>
                <li>Evaluate model performance with comprehensive metrics</li>
                <li>Visualize results and insights</li>
                <li>Export your trained model for production use</li>
              </ol>
            </div>
          </Card>
        </div>
      </main>
      <Footer />
    </div>
  )
}
