import type React from "react"
import type { Metadata } from "next"
import { Geist, Geist_Mono } from "next/font/google"
import { Analytics } from "@vercel/analytics/next"
import "./globals.css"

const _geist = Geist({ subsets: ["latin"] })
const _geistMono = Geist_Mono({ subsets: ["latin"] })

export const metadata: Metadata = {
  title: "ML Analytics Platform - Machine Learning & Data Analysis",
  description:
    "An interactive platform for Machine Learning and Data Analysis including regression, classification, clustering, and neural networks.",
  generator: "Ghizlane_afailal_trebak",
  icons: {
    icon: [
      {
        url: "/null.png",
        media: "(prefers-color-scheme: light)",
      },
      {
        url: "/null.png",
        media: "(prefers-color-scheme: dark)",
      },
      {
        url: "/null.svg",
        type: "image/svg+xml",
      },
    ],
    apple: "/null.png",
  },
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" className="dark">
      <body className={`font-sans antialiased`}>
        {children}
        <Analytics />
      </body>
    </html>
  )
}
