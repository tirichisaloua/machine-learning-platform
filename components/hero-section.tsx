"use client"

import Link from "next/link"
import { Button } from "@/components/ui/button"
import { ArrowRight, FileText } from "lucide-react"

export function HeroSection() {
  return (
    <section className="relative overflow-hidden pt-32 pb-20 px-4">
      {/* Background gradient orbs */}
      <div className="absolute top-20 left-1/4 w-96 h-96 bg-primary/20 rounded-full blur-[120px] animate-pulse" />
      <div className="absolute top-40 right-1/4 w-80 h-80 bg-accent/20 rounded-full blur-[100px] animate-pulse [animation-delay:1s]" />

      <div className="container mx-auto max-w-7xl relative z-10">
        <div className="grid lg:grid-cols-2 gap-12 items-center">
          {/* Left: Text content */}
          <div className="space-y-8">
            <div className="inline-block">
              <span className="px-3 py-1 text-xs font-medium rounded-full bg-primary/10 text-primary border border-primary/20">
                Machine Learning Platform
              </span>
            </div>

            <h1 className="text-5xl md:text-6xl lg:text-7xl font-bold leading-tight text-balance">
              Analyze Your Data.{" "}
              <span className="bg-clip-text text-transparent bg-gradient-to-r from-primary via-accent to-chart-3">
                Train Intelligent Models.
              </span>{" "}
              Visualize Powerful Insights.
            </h1>

            <p className="text-lg md:text-xl text-muted-foreground leading-relaxed max-w-xl text-pretty">
              An interactive platform for Machine Learning and Data Analysis including regression, classification,
              clustering, and neural networks.
            </p>

            <div className="flex flex-col sm:flex-row gap-4">
              <Link href="/app/import">
                <Button
                  size="lg"
                  className="bg-primary hover:bg-primary/90 text-primary-foreground font-medium group w-full sm:w-auto"
                >
                  Get Started
                  <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
              <Link href="/documentation">
                <Button
                  size="lg"
                  variant="outline"
                  className="border-border hover:bg-card font-medium w-full sm:w-auto bg-transparent"
                >
                  <FileText className="mr-2 h-4 w-4" />
                  View Documentation
                </Button>
              </Link>
            </div>
          </div>

          {/* Right: Animated mockup */}
          <div className="relative">
            <div className="glass-card rounded-2xl p-6 space-y-4">
              <div className="flex items-center gap-2">
                <div className="h-3 w-3 rounded-full bg-destructive" />
                <div className="h-3 w-3 rounded-full bg-chart-5" />
                <div className="h-3 w-3 rounded-full bg-chart-3" />
              </div>

              <div className="space-y-3">
                <div className="h-4 bg-muted rounded animate-pulse w-3/4" />
                <div className="h-4 bg-muted rounded animate-pulse w-full [animation-delay:0.2s]" />
                <div className="h-4 bg-muted rounded animate-pulse w-5/6 [animation-delay:0.4s]" />
              </div>

              <div className="grid grid-cols-2 gap-3 pt-4">
                <div className="glass-card p-4 rounded-xl space-y-2">
                  <div className="text-xs text-muted-foreground">R² Score</div>
                  <div className="text-2xl font-bold text-primary">0.94</div>
                </div>
                <div className="glass-card p-4 rounded-xl space-y-2">
                  <div className="text-xs text-muted-foreground">Accuracy</div>
                  <div className="text-2xl font-bold text-accent">96.2%</div>
                </div>
              </div>

              <div className="h-32 bg-muted/30 rounded-xl flex items-end gap-1 p-3">
                <div className="flex-1 bg-primary/40 rounded-t h-2/3 animate-pulse" />
                <div className="flex-1 bg-primary/60 rounded-t h-4/5 animate-pulse [animation-delay:0.1s]" />
                <div className="flex-1 bg-primary rounded-t h-full animate-pulse [animation-delay:0.2s]" />
                <div className="flex-1 bg-accent/60 rounded-t h-3/5 animate-pulse [animation-delay:0.3s]" />
                <div className="flex-1 bg-accent/40 rounded-t h-2/5 animate-pulse [animation-delay:0.4s]" />
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
