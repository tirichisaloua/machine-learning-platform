import { Database, Wrench, Brain, Target, BarChart3, Download } from "lucide-react"
import { Card } from "@/components/ui/card"

const features = [
  {
    icon: Database,
    title: "Data Import & Management",
    description: "Easily import CSV , .xls, .xlsx files or connect to external data sources for seamless data management.",
  },
  {
    icon: Wrench,
    title: "Data Cleaning & Preprocessing",
    description: "Powerful tools for data cleaning, transformation, and preparation for machine learning.",
  },
  {
    icon: Brain,
    title: "Machine Learning Models",
    description: "Access a wide range of ML algorithms including regression, classification, and clustering.",
  },
  {
    icon: Target,
    title: "Model Training & Validation",
    description: "Train models with advanced validation techniques and hyperparameter optimization.",
  },
  {
    icon: BarChart3,
    title: "Results Visualization",
    description: "Interactive charts and visualizations to understand model performance and insights.",
  },
  {
    icon: Download,
    title: "Export Models & Results",
    description: "Export trained models and analysis results in multiple formats for production use.",
  },
]

export function FeaturesSection() {
  return (
    <section className="py-20 px-4 relative">
      <div className="container mx-auto max-w-7xl">
        <div className="text-center space-y-4 mb-16">
          <h2 className="text-3xl md:text-4xl lg:text-5xl font-bold">
            Everything You Need for{" "}
            <span className="bg-clip-text text-transparent bg-gradient-to-r from-primary to-accent">ML Success</span>
          </h2>
          <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
            A comprehensive suite of tools for end-to-end machine learning workflows
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {features.map((feature, index) => (
            <Card
              key={index}
              className="glass-card p-6 hover:border-primary/30 transition-all duration-300 group cursor-pointer"
            >
              <div className="flex items-start gap-4">
                <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-primary/10 group-hover:bg-primary/20 transition-colors">
                  <feature.icon className="h-6 w-6 text-primary" />
                </div>
                <div className="space-y-2">
                  <h3 className="font-semibold text-lg group-hover:text-primary transition-colors">{feature.title}</h3>
                  <p className="text-sm text-muted-foreground leading-relaxed">{feature.description}</p>
                </div>
              </div>
            </Card>
          ))}
        </div>
      </div>
    </section>
  )
}
