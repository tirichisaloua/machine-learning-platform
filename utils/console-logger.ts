/**
 * Console Logging Utility for Algorithm Debugging
 * Provides structured logging and debugging information
 */

export type LogLevel = "info" | "debug" | "warn" | "error" | "success"

const colors = {
  info: "#3b82f6",
  debug: "#8b5cf6",
  warn: "#f59e0b",
  error: "#ef4444",
  success: "#10b981",
}

export class AlgorithmLogger {
  private algorithm: string

  constructor(algorithmName: string) {
    this.algorithm = algorithmName
  }

  private log(level: LogLevel, message: string, data?: any) {
    const color = colors[level]
    const timestamp = new Date().toLocaleTimeString()
    const prefix = `[${timestamp}] [${this.algorithm}] [${level.toUpperCase()}]`

    console.log(`%c${prefix}%c ${message}`, `color: ${color}; font-weight: bold;`, "color: inherit;")

    if (data !== undefined) {
      console.log(`%cData:`, "color: #666; font-weight: bold;", data)
    }
  }

  info(message: string, data?: any) {
    this.log("info", message, data)
  }

  debug(message: string, data?: any) {
    this.log("debug", message, data)
  }

  warn(message: string, data?: any) {
    this.log("warn", message, data)
  }

  error(message: string, data?: any) {
    this.log("error", message, data)
  }

  success(message: string, data?: any) {
    this.log("success", message, data)
  }

  logStep(stepNumber: number, title: string, metrics?: Record<string, any>) {
    console.log("%c━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", "color: #3b82f6;")
    this.info(`STEP ${stepNumber}: ${title}`)
    if (metrics) {
      console.table(metrics)
    }
    console.log("%c━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", "color: #3b82f6;")
  }

  group(label: string) {
    console.group(`%c${label}`, `color: ${colors.debug}; font-weight: bold;`)
  }

  groupEnd() {
    console.groupEnd()
  }
}
