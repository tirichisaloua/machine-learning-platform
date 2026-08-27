"use client"

import Link from "next/link"
import { usePathname } from "next/navigation"
import { cn } from "@/lib/utils"
import {
  Upload,
  FileSpreadsheet,
  Settings,
  Brain,
  PlayCircle,
  BarChart3,
  LineChart,
  Download,
  CheckCircle2,
} from "lucide-react"

const steps = [
  {
    id: "import",
    label: "Import Data",
    icon: Upload,
    href: "/app/import",
  },
  {
    id: "overview",
    label: "Data Overview",
    icon: FileSpreadsheet,
    href: "/app/overview",
  },
  {
    id: "preprocessing",
    label: "Preprocessing",
    icon: Settings,
    href: "/app/preprocessing",
  },
  {
    id: "model-selection",
    label: "Model Selection",
    icon: Brain,
    href: "/app/model-selection",
  },
  {
    id: "training",
    label: "Training",
    icon: PlayCircle,
    href: "/app/training",
  },
  {
    id: "evaluation",
    label: "Evaluation",
    icon: BarChart3,
    href: "/app/evaluation",
  },
  {
    id: "visualization",
    label: "Visualization",
    icon: LineChart,
    href: "/app/visualization",
  },
  {
    id: "interactive-viz",
    label: "Interactive Charts",
    icon: LineChart,
    href: "/app/interactive-visualization",
  },
  {
    id: "export",
    label: "Export Results",
    icon: Download,
    href: "/app/export",
  },
]

export function MlSidebar() {
  const pathname = usePathname()

  // Determine completed steps based on current step
  const currentStepIndex = steps.findIndex((step) => pathname?.includes(step.id))

  return (
    <aside className="w-64 border-r border-border bg-card/30 backdrop-blur-sm h-screen sticky top-0 overflow-y-auto">
      <div className="p-6">
        <h2 className="text-lg font-semibold mb-2">ML Pipeline</h2>
        <p className="text-sm text-muted-foreground">Follow the steps to train your model</p>
      </div>

      <nav className="px-3 pb-6">
        <ul className="space-y-1">
          {steps.map((step, index) => {
            const isActive = pathname?.includes(step.id)
            const isCompleted = currentStepIndex > index
            const Icon = step.icon

            return (
              <li key={step.id}>
                <Link
                  href={step.href}
                  className={cn(
                    "flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all group",
                    isActive
                      ? "bg-primary/10 text-primary border border-primary/20"
                      : "text-muted-foreground hover:text-foreground hover:bg-muted/50",
                  )}
                >
                  <div
                    className={cn(
                      "flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border transition-colors",
                      isActive
                        ? "bg-primary/20 border-primary/30"
                        : isCompleted
                          ? "bg-chart-3/20 border-chart-3/30"
                          : "bg-muted/50 border-border group-hover:border-primary/30",
                    )}
                  >
                    {isCompleted ? (
                      <CheckCircle2 className="h-4 w-4 text-chart-3" />
                    ) : (
                      <Icon className={cn("h-4 w-4", isActive ? "text-primary" : "text-muted-foreground")} />
                    )}
                  </div>
                  <span className="flex-1">{step.label}</span>
                  {isActive && <div className="h-2 w-2 rounded-full bg-primary" />}
                </Link>
              </li>
            )
          })}
        </ul>
      </nav>
    </aside>
  )
}
