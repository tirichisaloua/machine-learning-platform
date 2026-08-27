"use client"

import { useState } from "react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ArrowRight, Loader2, CheckCircle2, AlertCircle } from "lucide-react"
import { applyPreprocessing } from "@/lib/api-client"

export default function PreprocessingPage() {
  const router = useRouter()
  const [processing, setProcessing] = useState(false)
  const [success, setSuccess] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [missingStrategy, setMissingStrategy] = useState("mean")
  const [encodeCategorical, setEncodeCategorical] = useState(true)
  const [normalize, setNormalize] = useState(true)

  const handlePreprocess = async () => {
    console.log("- handlePreprocess called")
    setProcessing(true)
    setError(null)
    setSuccess(false)

    try {
      const data = await applyPreprocessing({
        missing_strategy: missingStrategy,
        encode_categorical: encodeCategorical,
        normalize: normalize,
      })

      console.log("- Preprocessing response data:", data)

      if (data.success) {
        console.log("- Preprocessing successful, redirecting...")
        setSuccess(true)
        setTimeout(() => {
          router.push("/app/model-selection")
        }, 1500)
      } else {
        throw new Error(data.error || "Preprocessing failed")
      }
    } catch (err) {
      console.error("- Preprocessing error:", err)
      setError(err instanceof Error ? err.message : "Preprocessing failed")
    } finally {
      setProcessing(false)
    }
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-5xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Data Preprocessing</h1>
        <p className="text-muted-foreground">Clean and prepare your data for machine learning</p>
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
            <p className="text-sm">Preprocessing completed successfully! Redirecting...</p>
          </div>
        </Card>
      )}

      {/* Preprocessing options */}
      <div className="grid md:grid-cols-2 gap-6 mb-8">
        <Card className="glass-card p-6">
          <h3 className="font-semibold mb-4">Missing Values Strategy</h3>
          <div className="space-y-4">
            <div>
              <Label htmlFor="missing-strategy" className="text-sm mb-2 block">
                How to handle missing values
              </Label>
              <Select value={missingStrategy} onValueChange={setMissingStrategy}>
                <SelectTrigger id="missing-strategy" className="bg-background/50">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="mean">Fill with Mean</SelectItem>
                  <SelectItem value="median">Fill with Median</SelectItem>
                  <SelectItem value="mode">Fill with Mode</SelectItem>
                  <SelectItem value="drop">Drop Rows</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground mt-2">
                {missingStrategy === "mean" && "Replace missing values with column mean (numeric only)"}
                {missingStrategy === "median" && "Replace missing values with column median (numeric only)"}
                {missingStrategy === "mode" && "Replace missing values with most frequent value"}
                {missingStrategy === "drop" && "Remove rows with any missing values"}
              </p>
            </div>
          </div>
        </Card>

        <Card className="glass-card p-6">
          <h3 className="font-semibold mb-4">Feature Engineering</h3>
          <div className="space-y-4">
            <div className="flex items-center space-x-2">
              <Checkbox
                id="normalize"
                checked={normalize}
                onCheckedChange={(checked) => setNormalize(checked as boolean)}
              />
              <Label htmlFor="normalize" className="text-sm cursor-pointer">
                Normalize features
              </Label>
            </div>
            <p className="text-xs text-muted-foreground ml-6">Scale numeric features to 0-1 range</p>

            <div className="flex items-center space-x-2">
              <Checkbox
                id="encode"
                checked={encodeCategorical}
                onCheckedChange={(checked) => setEncodeCategorical(checked as boolean)}
              />
              <Label htmlFor="encode" className="text-sm cursor-pointer">
                Encode categorical variables
              </Label>
            </div>
            <p className="text-xs text-muted-foreground ml-6">Convert text categories to numeric values</p>
          </div>
        </Card>
      </div>

      {/* Apply preprocessing button */}
      <Card className="glass-card p-6 mb-8">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-semibold mb-1">Ready to Preprocess</h3>
            <p className="text-sm text-muted-foreground">Apply the selected transformations to your dataset</p>
          </div>
          <Button
            onClick={handlePreprocess}
            disabled={processing}
            className="bg-accent hover:bg-accent/90 text-accent-foreground"
          >
            {processing ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Processing...
              </>
            ) : (
              "Apply Preprocessing"
            )}
          </Button>
        </div>
      </Card>

      {/* Navigation */}
      <div className="flex justify-between">
        <Link href="/app/overview">
          <Button variant="outline" className="bg-transparent">
            Back to Overview
          </Button>
        </Link>
        <Link href="/app/model-selection">
          <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group" disabled={!success}>
            Next: Model Selection
            <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
          </Button>
        </Link>
      </div>
    </div>
  )
}
