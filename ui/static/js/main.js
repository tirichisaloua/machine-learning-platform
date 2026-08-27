
document.addEventListener("DOMContentLoaded", () => {
  initAIApp()
})

function initAIApp() {

  initTooltips()

  
  initCardAnimations()
  initModelInteractions()

 
  initTheme()

  
  initCharts()

 
  showWelcomeMessage()
}

function initTooltips() {
  const tooltips = document.querySelectorAll("[data-tooltip]")
  tooltips.forEach((element) => {
    element.addEventListener("mouseenter", function (e) {
      const tooltip = document.createElement("div")
      tooltip.className = "ai-tooltip-popup"
      tooltip.textContent = this.getAttribute("data-tooltip")
      tooltip.style.position = "fixed"
      tooltip.style.left = e.pageX + "px"
      tooltip.style.top = e.pageY - 10 + "px"
      tooltip.style.transform = "translateY(-100%)"
      document.body.appendChild(tooltip)

      this.tooltipElement = tooltip
    })

    element.addEventListener("mouseleave", function () {
      if (this.tooltipElement) {
        this.tooltipElement.remove()
      }
    })
  })
}

function initCardAnimations() {
  const cards = document.querySelectorAll('.card, [class*="card"]')
  cards.forEach((card) => {
    card.addEventListener("mouseenter", function () {
      this.style.transform = "translateY(-5px)"
      this.style.transition = "transform 0.3s ease"
    })

    card.addEventListener("mouseleave", function () {
      this.style.transform = "translateY(0)"
    })
  })
}


function initModelInteractions() {
  const modelButtons = document.querySelectorAll("[data-model], .model-btn, .btn-train")
  modelButtons.forEach((btn) => {
    btn.addEventListener("click", function (e) {
      
      modelButtons.forEach((b) => b.classList.remove("active"))
      
      this.classList.add("active")
    })
  })
}

function initTheme() {
  const savedTheme = localStorage.getItem("theme") || "light"
  document.documentElement.setAttribute("data-theme", savedTheme)

  const themeToggle = document.querySelector("[data-theme-toggle]")
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const currentTheme = document.documentElement.getAttribute("data-theme")
      const newTheme = currentTheme === "light" ? "dark" : "light"
      document.documentElement.setAttribute("data-theme", newTheme)
      localStorage.setItem("theme", newTheme)
    })
  }
}


function initCharts() {

  const charts = document.querySelectorAll("[data-chart], .chart")
  charts.forEach((chart) => {
    if (chart.offsetHeight === 0) {
      return 
    }
   
  })
}


function showWelcomeMessage() {
  const welcomeElement = document.querySelector("[data-welcome], .welcome-message")
  if (welcomeElement) {
    welcomeElement.style.display = "block"
    welcomeElement.style.animation = "fadeIn 0.5s ease"
  }
}
