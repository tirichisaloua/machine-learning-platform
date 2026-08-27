import Link from "next/link"
import { Brain } from "lucide-react"

const footerSections = [
  {
    title: "Documentation",
    links: [
      { label: "Regression", href: "/documentation#regression" },
      { label: "Classification", href: "/documentation#classification" },
      { label: "Clustering", href: "/documentation#clustering" },
      { label: "Neural Networks", href: "/documentation#neural-networks" },
    ],
  },
  {
    title: "Resources",
    links: [
      { label: "GitHub", href: "https://github.com" },
      { label: "Google ML", href: "https://developers.google.com/machine-learning" },
      { label: "Scikit-learn", href: "https://scikit-learn.org" },
      { label: "TensorFlow", href: "https://tensorflow.org" },
    ],
  },
  {
    title: "Company",
    links: [
      { label: "About Us", href: "/about" },
      { label: "Contact", href: "/about#contact" },
      { label: "Privacy Policy", href: "/privacy" },
      { label: "Terms of Service", href: "/terms" },
    ],
  },
]

export function Footer() {
  return (
    <footer className="border-t border-border/40 bg-card/30 backdrop-blur-sm">
      <div className="container mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid md:grid-cols-4 gap-8">
          <div className="space-y-4">
            <Link href="/" className="flex items-center gap-2">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/10 border border-primary/20">
                <Brain className="h-5 w-5 text-primary" />
              </div>
              <span className="text-xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-primary via-accent to-chart-3">
                ML Analytics
              </span>
            </Link>
            <p className="text-sm text-muted-foreground">
              Empowering data scientists with powerful machine learning tools and insights.
            </p>
          </div>

          {footerSections.map((section) => (
            <div key={section.title}>
              <h3 className="font-semibold mb-4">{section.title}</h3>
              <ul className="space-y-3">
                {section.links.map((link) => (
                  <li key={link.label}>
                    <Link
                      href={link.href}
                      className="text-sm text-muted-foreground hover:text-foreground transition-colors"
                    >
                      {link.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 pt-8 border-t border-border/40 text-center text-sm text-muted-foreground">
          <p>&copy; {new Date().getFullYear()} ML Analytics Platform. All rights reserved.</p>
        </div>
      </div>
    </footer>
  )
}
