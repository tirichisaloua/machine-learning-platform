import type React from "react"
import { Navbar } from "@/components/navbar"
import { MlSidebar } from "@/components/ml-sidebar"

export default function AppLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <div className="min-h-screen">
      <Navbar />
      <div className="flex pt-16">
        <MlSidebar />
        <main className="flex-1 overflow-auto">{children}</main>
      </div>
    </div>
  )
}
