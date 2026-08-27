import { Card } from "@/components/ui/card"

export function DashboardPreview() {
  return (
    <section className="py-20 px-4 relative overflow-hidden">
      {/* Background glow */}
      <div className="absolute inset-0 bg-gradient-to-b from-transparent via-primary/5 to-transparent" />

      <div className="container mx-auto max-w-7xl relative z-10">
        <div className="text-center space-y-4 mb-16">
          <h2 className="text-3xl md:text-4xl lg:text-5xl font-bold">
            Powerful{" "}
            <span className="bg-clip-text text-transparent bg-gradient-to-r from-accent to-chart-3">ML Analytics</span>{" "}
            Dashboard
          </h2>
          <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
            Real-time insights with beautiful visualizations and comprehensive metrics
          </p>
        </div>

        <div className="glass-card rounded-2xl p-8 gradient-glow">
          <div className="grid md:grid-cols-3 gap-6 mb-6">
            <Card className="bg-card/50 p-6 space-y-2">
              <div className="text-sm text-muted-foreground">R² Score</div>
              <div className="text-4xl font-bold text-primary">0.94</div>
              <div className="text-xs text-chart-3">↑ 12% from baseline</div>
            </Card>
            <Card className="bg-card/50 p-6 space-y-2">
              <div className="text-sm text-muted-foreground">Accuracy</div>
              <div className="text-4xl font-bold text-accent">96.2%</div>
              <div className="text-xs text-chart-3">↑ 8.5% improvement</div>
            </Card>
            <Card className="bg-card/50 p-6 space-y-2">
              <div className="text-sm text-muted-foreground">Loss</div>
              <div className="text-4xl font-bold text-chart-3">0.032</div>
              <div className="text-xs text-chart-3">↓ 15% reduction</div>
            </Card>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            {/* Line chart mockup */}
            <Card className="bg-card/50 p-6">
              <div className="text-sm font-medium mb-4">Training Progress</div>
              <div className="h-48 flex items-end gap-2">
                {Array.from({ length: 20 }).map((_, i) => (
                  <div
                    key={i}
                    className="flex-1 bg-gradient-to-t from-primary to-accent rounded-t opacity-60 hover:opacity-100 transition-opacity"
                    style={{ height: `${Math.min(30 + i * 3, 100)}%` }}
                  />
                ))}
              </div>
            </Card>

            {/* Confusion matrix mockup */}
            <Card className="bg-card/50 p-6">
              <div className="text-sm font-medium mb-4">Confusion Matrix</div>
              <div className="grid grid-cols-3 gap-3 h-48">
                <div className="bg-primary/80 rounded-lg flex items-center justify-center text-2xl font-bold">95</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">3</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">2</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">1</div>
                <div className="bg-accent/80 rounded-lg flex items-center justify-center text-2xl font-bold">89</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">4</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">2</div>
                <div className="bg-muted/20 rounded-lg flex items-center justify-center text-sm">5</div>
                <div className="bg-chart-3/80 rounded-lg flex items-center justify-center text-2xl font-bold">92</div>
              </div>
            </Card>
          </div>
        </div>
      </div>
    </section>
  )
}
