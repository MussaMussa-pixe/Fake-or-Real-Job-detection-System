document.addEventListener('DOMContentLoaded', () => {
    const jobForm = document.getElementById('jobForm');
    const formContainer = document.querySelector('.form-container');
    const resultContainer = document.getElementById('resultContainer');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const resetBtn = document.getElementById('resetBtn');
    
    // Result elements
    const resultCard = document.getElementById('resultCard');
    const verdictEl = document.getElementById('verdict');
    const probTextEl = document.getElementById('probabilityText');
    const iconReal = document.getElementById('icon-real');
    const iconFake = document.getElementById('icon-fake');
    const progressFill = document.getElementById('progressFill');

    jobForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI Loading State
        const btnText = analyzeBtn.querySelector('.btn-text');
        const spinner = analyzeBtn.querySelector('.spinner');
        
        btnText.classList.add('hidden');
        spinner.classList.remove('hidden');
        analyzeBtn.disabled = true;

        // Collect form data
        const formData = {
            title: document.getElementById('title').value,
            company_profile: document.getElementById('company_profile').value,
            description: document.getElementById('description').value,
            requirements: document.getElementById('requirements').value,
            benefits: document.getElementById('benefits').value
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            showResults(data);
        } catch (error) {
            alert('Error analyzing job posting. Please try again.');
            console.error('Error:', error);
            
            // Reset Button
            btnText.classList.remove('hidden');
            spinner.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    function showResults(data) {
        // Hide form, show results
        formContainer.classList.add('hidden');
        resultContainer.classList.remove('hidden');

        // Reset previous classes
        resultCard.classList.remove('verdict-real', 'verdict-fake');
        iconReal.classList.add('hidden');
        iconFake.classList.add('hidden');

        const isFake = data.fraudulent;
        const fakeProb = (data.probability_fake * 100).toFixed(1);
        const realProb = (data.probability_real * 100).toFixed(1);

        if (isFake) {
            resultCard.classList.add('verdict-fake');
            iconFake.classList.remove('hidden');
            verdictEl.textContent = 'High Risk - Likely Fake';
            probTextEl.textContent = `Model is ${fakeProb}% confident that this job posting is fraudulent.`;
        } else {
            resultCard.classList.add('verdict-real');
            iconReal.classList.remove('hidden');
            verdictEl.textContent = 'Legitimate - Safe';
            probTextEl.textContent = `Model is ${realProb}% confident that this job posting is real.`;
        }

        // Animate progress bar (width represents Fake probability)
        // Ensure browser paints before animating width
        requestAnimationFrame(() => {
            progressFill.style.width = '0%';
            setTimeout(() => {
                progressFill.style.width = `${fakeProb}%`;
            }, 50);
        });
    }

    resetBtn.addEventListener('click', () => {
        // Show form, hide results
        resultContainer.classList.add('hidden');
        formContainer.classList.remove('hidden');
        
        // Reset Button State
        const btnText = analyzeBtn.querySelector('.btn-text');
        const spinner = analyzeBtn.querySelector('.spinner');
        btnText.classList.remove('hidden');
        spinner.classList.add('hidden');
        analyzeBtn.disabled = false;
    });
});
