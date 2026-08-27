import { Card } from "@/components/ui/card"

const examples = [
  {
    title: "Linear Regression Results",
    code: `from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

# Model Performance
r2_score = 0.94
mse = 0.032

print(f"R² Score: {r2_score}")
print(f"MSE: {mse}")`,
    metrics: { r2: "0.94", mse: "0.032" },
  },
  {
    title: "Random Forest Performance",
    code: `from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Evaluation
accuracy = 0.962
precision = 0.958

print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")`,
    metrics: { accuracy: "96.2%", precision: "95.8%" },
  },
  {
    title: "Neural Network Training",
    code: `import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])`,
    metrics: { loss: "0.045", accuracy: "98.1%" },
  },
]

export function CodeExamplesSection() {
  return (
    <section className="py-20 px-4">
      <div className="container mx-auto max-w-7xl">
        <div className="text-center space-y-4 mb-16">
          <h2 className="text-3xl md:text-4xl lg:text-5xl font-bold">
            Train Models{" "}
            <span className="bg-clip-text text-transparent bg-gradient-to-r from-chart-3 to-primary">With Ease</span>
          </h2>
          <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
            Build powerful machine learning models with intuitive interfaces and comprehensive results
          </p>
        </div>

        <div className="space-y-8">
          {examples.map((example, index) => (
            <Card key={index} className="glass-card overflow-hidden">
              <div className="grid md:grid-cols-3 gap-6 p-6">
                <div className="md:col-span-2 space-y-4">
                  <h3 className="text-xl font-semibold">{example.title}</h3>
                  <div className="bg-background/80 rounded-lg p-4 font-mono text-sm overflow-x-auto">
                    <pre className="text-muted-foreground">
                      <code>{example.code}</code>
                    </pre>
                  </div>
                </div>
                <div className="space-y-3">
                  <div className="text-sm font-medium text-muted-foreground">Results</div>
                  {Object.entries(example.metrics).map(([key, value]) => (
                    <div key={key} className="glass-card p-4 rounded-lg">
                      <div className="text-xs text-muted-foreground uppercase mb-1">{key}</div>
                      <div className="text-2xl font-bold text-primary">{value}</div>
                    </div>
                  ))}
                </div>
              </div>
            </Card>
          ))}
        </div>
      </div>
    </section>
  )
}
