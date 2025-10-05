const uploadForm = document.getElementById('upload-form');
const fileInput  = document.getElementById('file-input');
const webcam    = document.getElementById('webcam');
const captureBtn = document.getElementById('capture-btn');
const resultContainer = document.getElementById('result-container');
const resultText = document.getElementById('result-text');
const retryBtn    = document.getElementById('retry-btn');

navigator.mediaDevices.getUserMedia({ video: true })
  .then(stream => { webcam.srcObject = stream; })
  .catch(err => { console.error('Webcam error:', err); });

uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  hideResult();  

  const formData = new FormData();
  formData.append('file', fileInput.files[0]);

  const res = await fetch('/upload/', {
    method: 'POST',
    body: formData
  });
  const data = await res.json();
  showResult(`Upload result: ${data.result} (dist: ${data.distance?.toFixed(2)})`);
});

captureBtn.addEventListener('click', async () => {
  hideResult();

  const canvas = document.createElement('canvas');
  canvas.width  = webcam.videoWidth;
  canvas.height = webcam.videoHeight;
  canvas.getContext('2d').drawImage(webcam, 0, 0);

  const imageData = canvas.toDataURL('image/jpeg');

  const params = new URLSearchParams({ image_data: imageData });
  const res = await fetch('/webcam/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: params
  });
  const data = await res.json();
  showResult(`Webcam result: ${data.result} (dist: ${data.distance?.toFixed(2)})`);
});

function showResult(msg) {
  resultText.textContent = msg;
  resultContainer.classList.remove('hidden');
}
function hideResult() {
  resultContainer.classList.add('hidden');
}
retryBtn.addEventListener('click', () => hideResult());
