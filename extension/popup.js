
const modeInputs = document.querySelectorAll('input[name="mode"]');
const sensitivity = document.getElementById('sensitivity');
const sensitivityValue = document.getElementById('sensitivityValue');
const saveButton = document.getElementById('saveSettings');
const status = document.getElementById('status');

// Load saved settings
chrome.storage.local.get(
  {
    hatelensSettings: {
      mode: 'warning',
      sensitivity: 50
    }
  },
  (data) => {
    const settings = data.hatelensSettings;

    const selectedMode = document.querySelector(
      `input[name="mode"][value="${settings.mode}"]`
    );

    if (selectedMode) {
      selectedMode.checked = true;
    }

    sensitivity.value = settings.sensitivity;
    sensitivityValue.textContent = `${settings.sensitivity}%`;
  }
);

// Update displayed sensitivity
sensitivity.addEventListener('input', () => {
  sensitivityValue.textContent = `${sensitivity.value}%`;
});

// Save settings
saveButton.addEventListener('click', () => {
  const selectedMode = document.querySelector(
    'input[name="mode"]:checked'
  );

  if (!selectedMode) {
    status.textContent = 'Select a moderation mode.';
    return;
  }

  const settings = {
    mode: selectedMode.value,
    sensitivity: Number(sensitivity.value)
  };

  chrome.storage.local.set(
    { hatelensSettings: settings },
    () => {
      if (chrome.runtime.lastError) {
        status.textContent = 'Unable to save settings.';
        return;
      }

      status.textContent = 'Settings saved successfully.';
    }
  );
});
