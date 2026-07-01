document.addEventListener('DOMContentLoaded', () => {
    const dropArea = document.getElementById('dropArea');
    const fileInput = document.getElementById('fileInput');
    const fileMsg = document.getElementById('fileMsg');
    const form = document.getElementById('rankForm');
    const loader = document.getElementById('loader');
    const resultsList = document.getElementById('resultsList');
    const submitBtn = document.getElementById('submitBtn');
    const resultCount = document.getElementById('resultCount');

    // Drag and Drop functionality
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => {
            dropArea.classList.add('drag-over');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => {
            dropArea.classList.remove('drag-over');
        }, false);
    });

    dropArea.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        fileInput.files = files;
        updateFileMsg();
    });

    fileInput.addEventListener('change', updateFileMsg);

    function updateFileMsg() {
        const files = fileInput.files;
        if (files.length === 0) {
            fileMsg.textContent = 'Choose PDF or JSONL files or drag them here';
        } else if (files.length === 1) {
            fileMsg.textContent = files[0].name;
        } else {
            fileMsg.textContent = `${files.length} files selected`;
        }
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const files = fileInput.files;
        if (files.length === 0) {
            alert('Please select at least one candidate file.');
            return;
        }

        const jdText = document.getElementById('jdText').value;

        const formData = new FormData();
        formData.append('jd_text', jdText);
        for (let i = 0; i < files.length; i++) {
            formData.append('files', files[i]);
        }

        // Show loading state
        submitBtn.disabled = true;
        submitBtn.textContent = 'Processing...';
        resultsList.innerHTML = '';
        loader.style.display = 'flex';
        resultCount.textContent = '';

        try {
            const response = await fetch('/api/rank', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Failed to process candidates');
            }

            const data = await response.json();
            displayResults(data.results);
            
        } catch (error) {
            resultsList.innerHTML = `<div style="color: #ef4444; padding: 1rem; text-align: center;">Error: ${error.message}</div>`;
        } finally {
            loader.style.display = 'none';
            submitBtn.disabled = false;
            submitBtn.textContent = 'Rank Candidates';
        }
    });

    function displayResults(results) {
        if (!results || results.length === 0) {
            resultsList.innerHTML = '<div style="text-align: center; color: var(--text-secondary); padding: 2rem;">No candidates could be processed.</div>';
            return;
        }

        resultCount.textContent = `Showing top ${results.length} matches`;
        let html = '';

        results.forEach((c, index) => {
            const displayScore = (c.final_score * 100).toFixed(1);
            const sem = (c.scores.semantic * 100).toFixed(0);
            const str = (c.scores.structured * 100).toFixed(0);
            const beh = (c.scores.behavioral * 100).toFixed(0);
            
            let colorClass = 'card-low';
            if (c.final_score >= 0.6) colorClass = 'card-high';
            else if (c.final_score >= 0.4) colorClass = 'card-med';

            const delay = index * 0.1;
            
            html += `
                <div class="candidate-card ${colorClass}" style="animation-delay: ${delay}s">
                    <div class="card-header">
                        <div>
                            <div class="candidate-name">${c.rank}. ${c.candidate_name || c.candidate_id}</div>
                            <div class="candidate-title">${c.current_title} &bull; ${c.years_of_experience} yrs exp</div>
                        </div>
                        <div class="candidate-score-circle">${displayScore}</div>
                    </div>
                    <div class="score-breakdown">
                        <div class="score-item">Semantic <span>${sem}</span></div>
                        <div class="score-item">Structured <span>${str}</span></div>
                        <div class="score-item">Behavioral <span>${beh}</span></div>
                    </div>
                    <div class="reasoning">
                        " ${c.reasoning} "
                    </div>
                </div>
            `;
        });

        resultsList.innerHTML = html;
    }
});
