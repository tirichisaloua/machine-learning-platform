"use client"

import type React from "react"
import { useState, useEffect } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { ChevronLeft, ChevronRight, Play, Pause } from "lucide-react"

interface AlgorithmStep {
  step_number: number
  title: string
  description: string
  data: Record<string, any>
  metrics: Record<string, any>
  visual_data: Record<string, any>
}

interface AlgorithmVisualizerProps {
  steps: AlgorithmStep[]
  algorithmName: string
  renderStepVisualization: (step: AlgorithmStep, stepNumber: number) => React.ReactNode
  onStepChange?: (stepNumber: number) => void
}

export function AlgorithmVisualizer({
  steps,
  algorithmName,
  renderStepVisualization,
  onStepChange,
}: AlgorithmVisualizerProps) {
  const [currentStep, setCurrentStep] = useState(0)
  const [isAutoPlay, setIsAutoPlay] = useState(false)

  useEffect(() => {
    if (!isAutoPlay) return

    const interval = setInterval(() => {
      setCurrentStep((prev) => {
        if (prev < steps.length - 1) {
          const nextStep = prev + 1
          onStepChange?.(nextStep)
          return nextStep
        } else {
          setIsAutoPlay(false)
          return prev
        }
      })
    }, 2000)

    return () => clearInterval(interval)
  }, [isAutoPlay, steps.length, onStepChange])

  const handlePrevious = () => {
    setCurrentStep((prev) => Math.max(0, prev - 1))
    onStepChange?.(Math.max(0, currentStep - 1))
  }

  const handleNext = () => {
    setCurrentStep((prev) => Math.min(steps.length - 1, prev + 1))
    onStepChange?.(Math.min(steps.length - 1, currentStep + 1))
  }

  const step = steps[currentStep]

  useEffect(() => {
    if (step) {
      console.log(`- Step ${step.step_number}: ${step.title}`)
      console.log(`- Description: ${step.description}`)
      console.log(`- Data:`, step.data)
      console.log(`- Metrics:`, step.metrics)
      if (Object.keys(step.visual_data).length > 0) {
        console.log(`- Visual Data:`, step.visual_data)
      }
    }
  }, [step])

  if (!step) {
    return <div>No steps available</div>
  }

  return (
    <div className="w-full space-y-6">
      {/* Header */}
      <Card className="border-blue-200 bg-gradient-to-r from-blue-50 to-cyan-50">
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="text-2xl text-blue-900">{algorithmName}</CardTitle>
              <CardDescription className="text-blue-700">
                Step {currentStep + 1} of {steps.length}
              </CardDescription>
            </div>
            <div className="text-right">
              <div className="text-3xl font-bold text-blue-600">{step.step_number}</div>
              <div className="text-sm text-blue-600">of {steps.length}</div>
            </div>
          </div>
        </CardHeader>
      </Card>

      {/* Step Title and Description */}
      <Card>
        <CardHeader>
          <CardTitle className="text-xl text-gray-900">{step.title}</CardTitle>
          <CardDescription className="text-gray-700 text-base">{step.description}</CardDescription>
        </CardHeader>
      </Card>

      {/* Visualization Area */}
      <Card className="min-h-96">
        <CardHeader>
          <CardTitle className="text-lg">Visualization</CardTitle>
        </CardHeader>
        <CardContent>{renderStepVisualization(step, currentStep)}</CardContent>
      </Card>

      {/* Metrics Display */}
      {Object.keys(step.metrics).length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-lg">Metrics</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
              {Object.entries(step.metrics).map(([key, value]) => (
                <div key={key} className="flex flex-col">
                  <span className="text-sm font-medium text-gray-600 capitalize">{key.replace(/_/g, " ")}</span>
                  <span className="text-xl font-bold text-blue-600">
                    {typeof value === "number" ? value.toFixed(2) : String(value)}
                  </span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Navigation Controls */}
      <Card>
        <CardHeader>
          <CardTitle className="text-lg">Navigation</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap items-center justify-between gap-4">
            {/* Step Indicators */}
            <div className="flex flex-wrap gap-2">
              {steps.map((_, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    setCurrentStep(idx)
                    onStepChange?.(idx)
                  }}
                  className={`h-10 w-10 rounded-full font-semibold transition-all ${
                    idx === currentStep
                      ? "bg-blue-600 text-white ring-2 ring-blue-400"
                      : idx < currentStep
                        ? "bg-green-500 text-white"
                        : "bg-gray-200 text-gray-700 hover:bg-gray-300"
                  }`}
                >
                  {idx + 1}
                </button>
              ))}
            </div>

            {/* Control Buttons */}
            <div className="flex gap-3">
              <Button variant="outline" size="sm" onClick={handlePrevious} disabled={currentStep === 0}>
                <ChevronLeft className="h-4 w-4 mr-2" />
                Previous
              </Button>

              <Button variant="outline" size="sm" onClick={() => setIsAutoPlay(!isAutoPlay)}>
                {isAutoPlay ? (
                  <>
                    <Pause className="h-4 w-4 mr-2" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4 mr-2" />
                    Auto Play
                  </>
                )}
              </Button>

              <Button variant="outline" size="sm" onClick={handleNext} disabled={currentStep === steps.length - 1}>
                Next
                <ChevronRight className="h-4 w-4 ml-2" />
              </Button>
            </div>
          </div>

          {/* Progress Bar */}
          <div className="mt-4">
            <div className="h-2 w-full bg-gray-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-600 transition-all duration-300"
                style={{ width: `${((currentStep + 1) / steps.length) * 100}%` }}
              />
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
