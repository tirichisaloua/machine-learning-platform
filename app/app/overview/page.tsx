"use client"

import { useState, useEffect } from "react"
import Link from "next/link"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { ArrowRight, Loader2, AlertCircle } from "lucide-react"
import { getDatasetInfo } from "@/lib/api-client"

export default function OverviewPage() {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [datasetInfo, setDatasetInfo] = useState<any>(null)

  useEffect(() => {
    const fetchData = async () => {
      try {
        console.log("- Fetching dataset info...")
        setLoading(true)
        setError(null)
        const data = await getDatasetInfo()
        console.log("- Dataset info received:", data)
        setDatasetInfo(data)
      } catch (err) {
        console.error("- Error fetching dataset:", err)
        setError(err instanceof Error ? err.message : "Failed to load dataset")
      } finally {
        setLoading(false)
      }
    }

    fetchData()
  }, [])

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-6xl">
        <div className="flex items-center justify-center min-h-[400px]">
          <div className="text-center">
            <Loader2 className="h-12 w-12 mx-auto mb-4 text-primary animate-spin" />
            <p className="text-muted-foreground">Loading dataset...</p>
          </div>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="container mx-auto px-6 py-8 max-w-6xl">
        <Card className="glass-card p-6 border-destructive/50 bg-destructive/5">
          <div className="flex items-center gap-3 text-destructive mb-4">
            <AlertCircle className="h-5 w-5" />
            <p className="text-sm">{error}</p>
          </div>
          <Link href="/app/import">
            <Button variant="outline">Go Back to Import</Button>
          </Link>
        </Card>
      </div>
    )
  }

  const filename = datasetInfo?.filename || "dataset"
  const totalRows = datasetInfo?.shape?.[0] || 0
  const totalColumns = datasetInfo?.shape?.[1] || 0
  const columns = datasetInfo?.columns || []
  const dtypes = datasetInfo?.dtypes || {}
  const missingValues = datasetInfo?.missing_values || {}
  const headData = datasetInfo?.head || []

  const missingValuesCount = Object.values(missingValues).reduce(
    (sum: number, val: any) => sum + (typeof val === "number" ? val : 0),
    0,
  )

  return (
    <div className="container mx-auto px-6 py-8 max-w-6xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Data Overview</h1>
        <p className="text-muted-foreground">Explore your dataset and understand its structure</p>
        <p className="text-sm text-primary">Dataset: {filename}</p>
      </div>

      {/* Dataset stats */}
      <div className="grid md:grid-cols-4 gap-4 mb-8">
        <Card className="glass-card p-6">
          <div className="text-sm text-muted-foreground mb-1">Total Rows</div>
          <div className="text-3xl font-bold text-primary">{totalRows.toLocaleString()}</div>
        </Card>
        <Card className="glass-card p-6">
          <div className="text-sm text-muted-foreground mb-1">Columns</div>
          <div className="text-3xl font-bold text-accent">{totalColumns}</div>
        </Card>
        <Card className="glass-card p-6">
          <div className="text-sm text-muted-foreground mb-1">Missing Values</div>
          <div className="text-3xl font-bold text-chart-3">{missingValuesCount}</div>
        </Card>
        <Card className="glass-card p-6">
          <div className="text-sm text-muted-foreground mb-1">Data Types</div>
          <div className="text-3xl font-bold text-muted-foreground">{Object.keys(dtypes).length}</div>
        </Card>
      </div>

      {/* Data preview */}
      <Card className="glass-card p-6 mb-6">
        <h3 className="font-semibold mb-4">Data Preview (First 10 rows)</h3>
        <div className="overflow-x-auto">
          {headData && headData.length > 0 ? (
            <table className="w-full">
              <thead>
                <tr className="border-b border-border">
                  {columns.map((col: string) => (
                    <th key={col} className="text-left py-3 px-4 font-medium text-sm whitespace-nowrap">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {headData.slice(0, 10).map((row: any, idx: number) => (
                  <tr key={idx} className="border-b border-border/50 hover:bg-muted/30">
                    {columns.map((col: string) => (
                      <td key={col} className="py-3 px-4 text-sm whitespace-nowrap">
                        {row[col] !== null && row[col] !== undefined ? String(row[col]) : "N/A"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="text-muted-foreground">No data available</p>
          )}
        </div>
      </Card>

      {/* Column information */}
      <Card className="glass-card p-6 mb-8">
        <h3 className="font-semibold mb-4">Column Information</h3>
        <div className="space-y-3">
          {columns.map((col: string) => (
            <div key={col} className="flex justify-between items-center py-2 border-b border-border/50 last:border-0">
              <div className="flex items-center gap-3">
                <span className="text-sm font-medium">{col}</span>
                <span className="px-2 py-0.5 text-xs rounded-full bg-primary/10 text-primary border border-primary/20">
                  {dtypes[col] || "unknown"}
                </span>
              </div>
              <span className="text-sm text-muted-foreground">Missing: {missingValues[col] || 0}</span>
            </div>
          ))}
        </div>
      </Card>

      {/* Navigation */}
      <div className="flex justify-end">
        <Link href="/app/preprocessing">
          <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group">
            Next: Preprocessing
            <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
          </Button>
        </Link>
      </div>
    </div>
  )
}
