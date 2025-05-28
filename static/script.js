document.addEventListener('DOMContentLoaded', () => {
    // Get DOM elements
    const analyzeBtn = document.getElementById('analyze-btn');
    const clearBtn = document.getElementById('clear-btn');
    const newsText = document.getElementById('news-text');
    const resultSection = document.getElementById('result-section');
    const loading = document.getElementById('loading');
    const predictionText = document.getElementById('prediction-text');
    const confidenceText = document.getElementById('confidence-text');
    const confidenceMeter = document.getElementById('confidence-meter');
    const confidencePercentage = document.getElementById('confidence-percentage');
    const verdictIcon = document.getElementById('verdict-icon');

    // Handle article analysis
    analyzeBtn.addEventListener('click', async () => {
        const text = newsText.value.trim();
        
        if (!text) {
            showToast('Please enter some text to analyze');
            newsText.focus();
            return;
        }

        // Show loading state
        loading.style.display = 'block';
        resultSection.style.display = 'none';
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Processing...';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text }),
            });

            const data = await response.json();

            if (response.ok) {
                // Update verdict icon
                verdictIcon.innerHTML = data.prediction === 'Fake' 
                    ? '<i class="fas fa-times-circle"></i>' 
                    : '<i class="fas fa-check-circle"></i>';
                
                // Add appropriate class
                verdictIcon.className = 'verdict-icon ' + (data.prediction === 'Fake' ? 'fake' : 'real');
                
                // Update prediction text
                predictionText.textContent = `This article appears to be ${data.prediction}`;
                
                // Update confidence text and meter
                const confidenceValue = data.confidence.toFixed(1);
                confidenceText.textContent = `Our model is ${confidenceValue}% confident in this assessment`;
                confidencePercentage.textContent = `${confidenceValue}%`;
                
                // Animate confidence meter with a delay for visual effect
                setTimeout(() => {
                    confidenceMeter.style.width = `${data.confidence}%`;
                    
                    // Set color based on prediction
                    confidenceMeter.style.backgroundColor = 
                        data.prediction === 'Fake' ? 'var(--danger-color)' : 'var(--success-color)';
                }, 300);
                
                // Show results with animation
                resultSection.style.display = 'block';
                resultSection.scrollIntoView({ behavior: 'smooth' });
            } else {
                throw new Error(data.error || 'Failed to analyze text');
            }
        } catch (error) {
            showToast('Error: ' + error.message);
            console.error('Error during analysis:', error);
        } finally {
            loading.style.display = 'none';
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = '<i class="fas fa-search"></i> Analyze Article';
        }
    });

    // Clear button functionality
    clearBtn.addEventListener('click', () => {
        newsText.value = '';
        resultSection.style.display = 'none';
        document.getElementById('source-info').style.display = 'none';
        newsText.focus();
    });

    // Add input validation
    newsText.addEventListener('input', () => {
        if (newsText.value.trim()) {
            analyzeBtn.classList.add('active');
        } else {
            analyzeBtn.classList.remove('active');
        }
    });
    
    // Enter key for submission
    newsText.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.ctrlKey) {
            analyzeBtn.click();
        }
    });
    
    // Simple toast notification function
    function showToast(message) {
        // Check if a toast container already exists
        let toastContainer = document.querySelector('.toast-container');
        
        // Create one if it doesn't exist
        if (!toastContainer) {
            toastContainer = document.createElement('div');
            toastContainer.className = 'toast-container';
            document.body.appendChild(toastContainer);
            
            // Add toast container styles
            const style = document.createElement('style');
            style.textContent = `
                .toast-container {
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    z-index: 1000;
                }
                .toast {
                    background-color: rgba(51, 51, 51, 0.9);
                    color: white;
                    padding: 12px 20px;
                    border-radius: 4px;
                    margin-bottom: 10px;
                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                    display: flex;
                    align-items: center;
                    animation: slideIn 0.3s, fadeOut 0.5s 2.5s forwards;
                    max-width: 300px;
                }
                .toast i {
                    margin-right: 10px;
                }
                @keyframes slideIn {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes fadeOut {
                    from { opacity: 1; }
                    to { opacity: 0; display: none; }
                }
            `;
            document.head.appendChild(style);
        }
        
        // Create toast
        const toast = document.createElement('div');
        toast.className = 'toast';
        toast.innerHTML = `<i class="fas fa-info-circle"></i>${message}`;
        
        // Add to container
        toastContainer.appendChild(toast);
        
        // Remove after animation
        setTimeout(() => {
            toast.remove();
        }, 3000);
    }

    document.getElementById('generate-btn').addEventListener('click', async function() {
        try {
            const response = await fetch('/generate-news');
            const data = await response.json();
            
            if (data.error) {
                alert('Error generating news: ' + data.error);
                return;
            }
            
            // Update source information
            const sourceInfo = document.getElementById('source-info');
            const sourceType = document.getElementById('source-type');
            const subjectType = document.getElementById('subject-type');
            
            sourceType.textContent = data.type;
            sourceType.setAttribute('data-type', data.type);
            subjectType.textContent = data.subject;
            sourceInfo.style.display = 'flex';
            
            // Update textarea with just the title and content
            const textarea = document.getElementById('news-text');
            textarea.value = `Title: ${data.title}\n\n${data.text}`;
            
            // Show a toast notification about the source
            showToast(`Generated ${data.type.toLowerCase()} news article`);
            
            // Automatically trigger analysis
            document.getElementById('analyze-btn').click();
        } catch (error) {
            console.error('Error:', error);
            alert('Error generating news. Please try again.');
        }
    });
}); 