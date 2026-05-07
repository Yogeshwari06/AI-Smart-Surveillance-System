const statusElement = document.getElementById('status');
const apiResponseElement = document.getElementById('apiResponse');
const videoStream = document.getElementById('videoStream');

async function fetchApiStatus() {
  try {
    const response = await fetch('/api/status');
    const json = await response.json();
    apiResponseElement.textContent = JSON.stringify(json, null, 2);
  } catch (error) {
    apiResponseElement.textContent = `Unable to connect to API.\n${error}`;
  }
}

videoStream.addEventListener('load', () => {
  statusElement.textContent = 'Processing';
});

videoStream.addEventListener('error', () => {
  statusElement.textContent = 'Error loading video feed';
});

document.getElementById('checkApi').addEventListener('click', fetchApiStatus);
fetchApiStatus();
