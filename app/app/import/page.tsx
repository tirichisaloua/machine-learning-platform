"use client"

import type React from "react"

import { useState } from "react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { Card } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Upload, Link2, ArrowRight, FileSpreadsheet, Loader2, CheckCircle2, AlertCircle } from "lucide-react"
import { uploadDataset, loadSampleDataset, uploadFromUrl } from "@/lib/api-client"

export default function ImportPage() {
  const router = useRouter()
  const [dragActive, setDragActive] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadSuccess, setUploadSuccess] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [urlInput, setUrlInput] = useState("")
  const [loadingSample, setLoadingSample] = useState<string | null>(null)

  const handleFileUpload = async (file: File) => {
    if (!file) return

    setUploading(true)
    setError(null)
    setUploadSuccess(false)

    try {
      console.log("[REACT] Starting upload for:", file.name)
      const data = await uploadDataset(file)

      if (data.success) {
        setUploadSuccess(true)
        console.log("[REACT] File uploaded successfully:", data.filename)
        setTimeout(() => {
          router.push("/app/overview")
        }, 1500)
      } else {
        setError(data.error || "Upload failed")
      }
    } catch (err) {
      console.error("[REACT] Upload error:", err)
      setError(err instanceof Error ? err.message : "Upload failed. Please check Flask server connection.")
    } finally {
      setUploading(false)
    }
  }

  const handleSampleDataset = async (datasetName: string) => {
    setLoadingSample(datasetName)
    setError(null)
    setUploadSuccess(false)

    try {
      console.log("[REACT] Loading sample dataset:", datasetName)
      const data = await loadSampleDataset(datasetName)

      if (data.success) {
        setUploadSuccess(true)
        console.log("[REACT] Sample dataset loaded:", data.filename)
        setTimeout(() => {
          router.push("/app/overview")
        }, 1500)
      } else {
        setError(data.error || "Failed to load sample dataset")
      }
    } catch (err) {
      console.error("[REACT] Sample dataset error:", err)
      setError(err instanceof Error ? err.message : "Failed to load sample dataset")
    } finally {
      setLoadingSample(null)
    }
  }

  const handleUrlImport = async () => {
    if (!urlInput.trim()) {
      setError("Please enter a URL")
      return
    }

    setUploading(true)
    setError(null)
    setUploadSuccess(false)

    try {
      console.log("[REACT] Importing from URL:", urlInput)
      const data = await uploadFromUrl(urlInput)

      if (data.success) {
        setUploadSuccess(true)
        console.log("[REACT] URL import successful:", data.filename)
        setTimeout(() => {
          router.push("/app/overview")
        }, 1500)
      } else {
        setError(data.error || "Failed to import from URL")
      }
    } catch (err) {
      console.error("[REACT] URL import error:", err)
      setError(err instanceof Error ? err.message : "Failed to import from URL")
    } finally {
      setUploading(false)
    }
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      setSelectedFile(file)
      handleFileUpload(file)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    const file = e.dataTransfer.files?.[0]
    if (file) {
      setSelectedFile(file)
      handleFileUpload(file)
    }
  }

  return (
    <div className="container mx-auto px-6 py-8 max-w-5xl">
      <div className="space-y-2 mb-8">
        <h1 className="text-3xl md:text-4xl font-bold">Import Your Data</h1>
        <p className="text-muted-foreground">Upload a CSV , .xls, .xlsx file or import from a URL to get started</p>
      </div>

      {error && (
        <Card className="glass-card p-4 mb-6 border-destructive/50 bg-destructive/5">
          <div className="flex items-start gap-3 text-destructive">
            <AlertCircle className="h-5 w-5 mt-0.5 flex-shrink-0" />
            <div className="flex-1">
              <p className="text-sm font-medium mb-1">Error</p>
              <p className="text-xs">{error}</p>
            </div>
          </div>
        </Card>
      )}

      {uploadSuccess && (
        <Card className="glass-card p-4 mb-6 border-chart-3/50 bg-chart-3/5">
          <div className="flex items-center gap-3 text-chart-3">
            <CheckCircle2 className="h-5 w-5" />
            <p className="text-sm">Data loaded successfully! Redirecting...</p>
          </div>
        </Card>
      )}

      <div className="grid md:grid-cols-2 gap-6 mb-8">
        {/* Upload CSV */}
        <Card className="glass-card p-6">
          <div className="space-y-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 border border-primary/20">
                <Upload className="h-5 w-5 text-primary" />
              </div>
              <div>
                <h3 className="font-semibold">Upload CSV File or .xls, .xlsx </h3>
                <p className="text-sm text-muted-foreground">Drag and drop or browse</p>
              </div>
            </div>

            <div
              className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
                dragActive ? "border-primary bg-primary/5" : "border-border hover:border-primary/50 hover:bg-muted/30"
              } ${uploading ? "opacity-50 pointer-events-none" : ""}`}
              onDragEnter={() => setDragActive(true)}
              onDragLeave={() => setDragActive(false)}
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
            >
              {uploading && !urlInput ? (
                <>
                  <Loader2 className="h-12 w-12 mx-auto mb-4 text-primary animate-spin" />
                  <p className="text-sm text-muted-foreground">Uploading...</p>
                </>
              ) : (
                <>
                  <FileSpreadsheet className="h-12 w-12 mx-auto mb-4 text-muted-foreground" />
                  <p className="text-sm text-muted-foreground mb-2">Drag and drop your CSV, .xls, .xlsx file here</p>
                  <p className="text-xs text-muted-foreground mb-4">or</p>
                  <Button variant="outline" className="bg-transparent" asChild>
                    <label htmlFor="file-upload" className="cursor-pointer">
                      Browse Files
                      <input
                        id="file-upload"
                        type="file"
                        accept=".csv,.xlsx,.xls"
                        className="hidden"
                        onChange={handleFileChange}
                        disabled={uploading}
                      />
                    </label>
                  </Button>
                </>
              )}
            </div>

            {selectedFile && <div className="text-sm text-muted-foreground">Selected: {selectedFile.name}</div>}
          </div>
        </Card>

        {/* Import from URL */}
        <Card className="glass-card p-6">
          <div className="space-y-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent/10 border border-accent/20">
                <Link2 className="h-5 w-5 text-accent" />
              </div>
              <div>
                <h3 className="font-semibold">Import from URL</h3>
                <p className="text-sm text-muted-foreground">Load data from external source</p>
              </div>
            </div>

            <div className="space-y-4">
              <div>
                <Label htmlFor="url">Data Source URL</Label>
                <Input
                  id="url"
                  type="url"
                  placeholder="https://example.com/data.csv"
                  className="mt-1.5 bg-background/50"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  disabled={uploading}
                />
              </div>
              <Button
                className="w-full bg-accent hover:bg-accent/90 text-accent-foreground"
                onClick={handleUrlImport}
                disabled={uploading || !urlInput.trim()}
              >
                {uploading ? (
                  <>
                    <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                    Importing...
                  </>
                ) : (
                  "Import from URL"
                )}
              </Button>
            </div>
          </div>
        </Card>
      </div>

      {/* Sample datasets */}
      <Card className="glass-card p-6">
        <h3 className="font-semibold mb-4">Or try a sample dataset</h3>
        <div className="grid sm:grid-cols-3 gap-3">
          <Button
            variant="outline"
            className="justify-start bg-transparent"
            onClick={() => handleSampleDataset("iris")}
            disabled={uploading || loadingSample !== null}
          >
            {loadingSample === "iris" ? (
              <>
                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                Loading...
              </>
            ) : (
              <>
                <FileSpreadsheet className="h-4 w-4 mr-2" />
                Iris Dataset
              </>
            )}
          </Button>
          <Button
            variant="outline"
            className="justify-start bg-transparent"
            onClick={() => handleSampleDataset("housing")}
            disabled={uploading || loadingSample !== null}
          >
            {loadingSample === "housing" ? (
              <>
                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                Loading...
              </>
            ) : (
              <>
                <FileSpreadsheet className="h-4 w-4 mr-2" />
                Housing Prices
              </>
            )}
          </Button>
          <Button
            variant="outline"
            className="justify-start bg-transparent"
            onClick={() => handleSampleDataset("customers")}
            disabled={uploading || loadingSample !== null}
          >
            {loadingSample === "customers" ? (
              <>
                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                Loading...
              </>
            ) : (
              <>
                <FileSpreadsheet className="h-4 w-4 mr-2" />
                Customer Data
              </>
            )}
          </Button>
        </div>
      </Card>

      {/* Navigation */}
      <div className="flex justify-end mt-8">
        <Link href="/app/overview">
          <Button className="bg-primary hover:bg-primary/90 text-primary-foreground group" disabled={!uploadSuccess}>
            Next: Data Overview
            <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
          </Button>
        </Link>
      </div>
    </div>
  )
}
