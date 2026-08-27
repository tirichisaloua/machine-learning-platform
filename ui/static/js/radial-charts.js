
class RadialChart {
    constructor(element, options = {}) {
        this.element = element;
        this.options = {
            value: options.value || 0,
            max: options.max || 100,
            size: options.size || 180,
            strokeWidth: options.strokeWidth || 12,
            color: options.color || 'primary',
            showIcon: options.showIcon !== false,
            showLabel: options.showLabel !== false,
            animationDuration: options.animationDuration || 1500,
            ...options
        };
        
        this.radius = (this.options.size - this.options.strokeWidth) / 2;
        this.circumference = 2 * Math.PI * this.radius;
        this.init();
    }
    
    init() {
        this.createSVG();
        this.animate();
        this.setupTooltip();
    }
    
    createSVG() {
       
        const existingSVG = this.element.querySelector('.radial-chart svg');
        if (existingSVG) {
            return; 
        }
        
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('width', this.options.size);
        svg.setAttribute('height', this.options.size);
        svg.setAttribute('viewBox', `0 0 ${this.options.size} ${this.options.size}`);
        svg.style.transform = 'rotate(-90deg)';
        
   
        const bgCircle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        bgCircle.setAttribute('cx', this.options.size / 2);
        bgCircle.setAttribute('cy', this.options.size / 2);
        bgCircle.setAttribute('r', this.radius);
        bgCircle.setAttribute('fill', 'none');
        bgCircle.setAttribute('stroke', '#334155');
        bgCircle.setAttribute('stroke-width', this.options.strokeWidth);
        bgCircle.classList.add('radial-bg');
        
      
        const progressCircle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        progressCircle.setAttribute('cx', this.options.size / 2);
        progressCircle.setAttribute('cy', this.options.size / 2);
        progressCircle.setAttribute('r', this.radius);
        progressCircle.setAttribute('fill', 'none');
        progressCircle.setAttribute('stroke-width', this.options.strokeWidth);
        progressCircle.setAttribute('stroke-linecap', 'round');
        progressCircle.setAttribute('stroke-dasharray', this.circumference);
        progressCircle.setAttribute('stroke-dashoffset', this.circumference);
        progressCircle.classList.add('radial-progress');
        
        const colorClass = this.element.classList.contains('success') ? 'success' :
                          this.element.classList.contains('warning') ? 'warning' :
                          this.element.classList.contains('info') ? 'info' :
                          this.element.classList.contains('primary') ? 'primary' :
                          this.element.classList.contains('secondary') ? 'secondary' :
                          this.element.classList.contains('cyan') ? 'cyan' :
                          this.element.classList.contains('pink') ? 'pink' : 'primary';
        
        svg.appendChild(bgCircle);
        svg.appendChild(progressCircle);
        
      
        const chartContainer = this.element.querySelector('.radial-chart');
        if (chartContainer) {
            chartContainer.appendChild(svg);
        }
    }
    
    animate() {
        const percentage = Math.min((this.options.value / this.options.max) * 100, 100);
        const offset = this.circumference - (percentage / 100) * this.circumference;
        
        const progressCircle = this.element.querySelector('.radial-progress');
        if (progressCircle) {
           
            progressCircle.style.strokeDashoffset = this.circumference;
            
            setTimeout(() => {
                progressCircle.style.transition = `stroke-dashoffset ${this.options.animationDuration}ms cubic-bezier(0.4, 0, 0.2, 1)`;
                progressCircle.style.strokeDashoffset = offset;
            }, 200);
        }
        
        
        this.updateValue();
    }
    
    updateValue() {
        const valueElement = this.element.querySelector('.radial-value-number');
        const unit = this.options.unit || '';
        const format = this.options.format || 'number';
        
        if (valueElement) {
            let displayValue;
            
            if (format === 'percentage') {
                const percentage = (this.options.value / this.options.max) * 100;
                displayValue = percentage.toFixed(1) + '%';
            } else if (format === 'integer') {
                displayValue = Math.round(this.options.value).toLocaleString();
            } else if (format === 'decimal') {
                displayValue = this.options.value.toFixed(2);
            } else {
                displayValue = this.options.value.toLocaleString();
            }
            
            valueElement.textContent = displayValue + (unit ? ' ' + unit : '');
        }
    }
    
    setupTooltip() {
        if (this.options.tooltip) {
            const tooltip = document.createElement('div');
            tooltip.classList.add('radial-tooltip');
            tooltip.textContent = this.options.tooltip;
            this.element.appendChild(tooltip);
        }
    }
    
    updateValue(newValue) {
        this.options.value = newValue;
        this.animate();
    }
}


document.addEventListener('DOMContentLoaded', function() {
    initializeRadialCharts();
});

function initializeRadialCharts() {
    const radialStats = document.querySelectorAll('.radial-stat[data-value]');
    
    radialStats.forEach(stat => {
        const value = parseFloat(stat.getAttribute('data-value')) || 0;
        const max = parseFloat(stat.getAttribute('data-max')) || 100;
        const color = stat.getAttribute('data-color') || 'primary';
        const format = stat.getAttribute('data-format') || 'number';
        const unit = stat.getAttribute('data-unit') || '';
        const tooltip = stat.getAttribute('data-tooltip') || '';
        
        
        const chart = new RadialChart(stat, {
            value: value,
            max: max,
            color: color,
            format: format,
            unit: unit,
            tooltip: tooltip
        });
        
       
        stat.radialChart = chart;
    });
}


function createRadialChart(containerId, options) {
    const container = document.getElementById(containerId);
    if (!container) return null;
    
    const stat = document.createElement('div');
    stat.classList.add('radial-stat', options.color || 'primary');
    
    if (options.icon) {
        const icon = document.createElement('i');
        icon.className = options.icon;
        icon.classList.add('radial-icon');
        stat.appendChild(icon);
    }
    
    const chartDiv = document.createElement('div');
    chartDiv.classList.add('radial-chart');
    stat.appendChild(chartDiv);
    
    const valueDiv = document.createElement('div');
    valueDiv.classList.add('radial-value');
    valueDiv.innerHTML = `
        <span class="radial-value-number"></span>
        ${options.unit ? `<span class="radial-value-unit">${options.unit}</span>` : ''}
    `;
    chartDiv.appendChild(valueDiv);
    
    if (options.label) {
        const label = document.createElement('div');
        label.classList.add('radial-label');
        label.textContent = options.label;
        stat.appendChild(label);
    }
    
    if (options.subtitle) {
        const subtitle = document.createElement('div');
        subtitle.classList.add('radial-subtitle');
        subtitle.textContent = options.subtitle;
        stat.appendChild(subtitle);
    }
    
    container.appendChild(stat);
    
    const chart = new RadialChart(stat, options);
    stat.radialChart = chart;
    
    return chart;
}


window.RadialChart = RadialChart;
window.createRadialChart = createRadialChart;
window.initializeRadialCharts = initializeRadialCharts;
