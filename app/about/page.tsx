import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { Card } from "@/components/ui/card"
import { Brain, Users, Zap, Shield } from "lucide-react"

const features = [
  {
    icon: Brain,
    title: "Intelligent Algorithms",
    description:
      "Access state-of-the-art machine learning algorithms including regression, classification, clustering, and neural networks.",
  },
  {
    icon: Users,
    title: "User-Friendly Interface",
    description:
      "Intuitive design that makes complex ML workflows accessible to both beginners and experienced data scientists.",
  },
  {
    icon: Zap,
    title: "Fast & Efficient",
    description:
      "Optimized processing pipeline that trains models quickly and delivers results in real-time with minimal latency.",
  },
  {
    icon: Shield,
    title: "Secure & Reliable",
    description:
      "Enterprise-grade security with data encryption, secure model storage, and reliable infrastructure for production use.",
  },
]

const team = [
  {
    name: "Dr. Sarah Chen",
    role: "Chief Data Scientist",
    description: "PhD in Machine Learning from MIT, 15+ years in AI research",
  },
  {
    name: "Michael Rodriguez",
    role: "Lead Engineer",
    description: "Former Google engineer, specializing in scalable ML systems",
  },
  {
    name: "Emily Watson",
    role: "Product Designer",
    description: "10+ years designing intuitive data science tools",
  },
  {
    name: "David Kim",
    role: "ML Research Lead",
    description: "Published researcher in deep learning and neural networks",
  },
]

export default function AboutPage() {
  return (
    <div className="min-h-screen">
      <Navbar />
      <main className="pt-24 pb-16 px-4">
        <div className="container mx-auto max-w-5xl">
          {/* Hero Section */}
          <div className="text-center space-y-4 mb-16">
            <h1 className="text-4xl md:text-5xl font-bold">
              About{" "}
              <span className="bg-clip-text text-transparent bg-gradient-to-r from-primary to-accent">
                ML Analytics
              </span>
            </h1>
            <p className="text-lg text-muted-foreground max-w-2xl mx-auto leading-relaxed">
              We're on a mission to democratize machine learning and make advanced analytics accessible to everyone
            </p>
          </div>

          {/* Mission Statement */}
          <Card className="glass-card p-8 mb-12">
            <h2 className="text-2xl font-bold mb-4">Our Mission</h2>
            <p className="text-muted-foreground leading-relaxed mb-4">
              ML Analytics Platform was created to bridge the gap between complex machine learning theory and practical
              application. We believe that powerful AI tools should be accessible to data scientists, researchers, and
              businesses of all sizes.
            </p>
            <p className="text-muted-foreground leading-relaxed">
              Our platform combines cutting-edge algorithms with an intuitive interface, enabling users to train,
              evaluate, and deploy machine learning models without extensive coding knowledge. Whether you're analyzing
              customer data, predicting trends, or building intelligent systems, we provide the tools you need to
              succeed.
            </p>
          </Card>

          {/* Features */}
          <div className="mb-12">
            <h2 className="text-2xl font-bold mb-8 text-center">Why Choose Us</h2>
            <div className="grid md:grid-cols-2 gap-6">
              {features.map((feature) => {
                const Icon = feature.icon
                return (
                  <Card key={feature.title} className="glass-card p-6">
                    <div className="flex items-start gap-4">
                      <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-primary/10 border border-primary/20">
                        <Icon className="h-6 w-6 text-primary" />
                      </div>
                      <div>
                        <h3 className="font-semibold mb-2">{feature.title}</h3>
                        <p className="text-sm text-muted-foreground leading-relaxed">{feature.description}</p>
                      </div>
                    </div>
                  </Card>
                )
              })}
            </div>
          </div>

   
       
        </div>
      </main>
      <Footer />
    </div>
  )
}
