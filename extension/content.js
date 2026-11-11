
function analyzeRedditComments() {
  document.querySelectorAll('shreddit-comment').forEach(comment => {
    if (comment.hasAttribute('data-hatelens-processed')) return;

    const textElement = comment.querySelector('[slot="comment"]');
    if (!textElement?.innerText.trim()) return;

    addAnalyzeButton(comment, textElement.innerText.trim(),textElement);
  });
}

function analyzeInstagramComments() {
  document.querySelectorAll('span[dir="auto"]').forEach(textElement => {
    if (textElement.closest('a')) return;

    const text = textElement.innerText.trim();

    if (!text || text.length < 20) return;

    const container = textElement.parentElement
      ?.parentElement?.parentElement;

    if (!container || container.hasAttribute('data-hatelens-processed')) {
      return;
    }

    addAnalyzeButton(container, text,textElement);
  });
}



function addAnalyzeButton(container, commentText,commentElement) {
  if (container.querySelector('.hatelens-container')) return;

  container.setAttribute('data-hatelens-processed', 'true');

  const wrapper = document.createElement('div');
  wrapper.className = 'hatelens-container';

  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'hatelens-button';
  button.textContent = 'Analyze with HateLens';
  button.style.pointerEvents = 'auto';
  button.style.position = 'relative';
  button.style.zIndex = '999999';

  wrapper.style.position = 'relative';
  wrapper.style.zIndex = '999999';

  const result = document.createElement('div');
  result.className = 'hatelens-result';

  button.addEventListener('click', async (event) => {
    event.preventDefault();
    event.stopPropagation();
    event.stopImmediatePropagation();

    if (button.disabled) return;

    button.disabled = true;
    button.textContent = 'Analyzing...';
    result.replaceChildren();

    const status = document.createElement('p');
    status.textContent = 'Analysing comment...';
    result.appendChild(status);

    try {
      const response = await new Promise((resolve, reject) => {
        chrome.runtime.sendMessage(
          {
            type: 'HATELENS_ANALYZE',
            comment: commentText
          },
          reply => {
            if (chrome.runtime.lastError) {
              reject(new Error(chrome.runtime.lastError.message));
              return;
            }
            resolve(reply);
          }
        );
      });

      if (!response?.success) {
        throw new Error(response?.error || 'Analysis failed');
      }

      const data = response.data;
     
      // Save analysis history for HateLens analytics
      const history = await chrome.storage.local.get({
        hatelensHistory: []
      });

      history.hatelensHistory.push({
        comment: commentText,
        prediction: data.prediction,
        hate_probability: data.hate_probability,
        not_hate_probability: data.not_hate_probability,
        platform: location.hostname,
        timestamp: new Date().toISOString()
      });

      await chrome.storage.local.set({
        hatelensHistory: history.hatelensHistory
      });

      result.replaceChildren();

      const heading = document.createElement('strong');
      heading.textContent =
        `${data.prediction} | Hate probability: ` +
        `${(data.hate_probability * 100).toFixed(2)}%`;

      heading.style.color =
        data.prediction === 'Hate' ? '#dc2626' : '#16a34a';

      result.appendChild(heading);

      const explanation = document.createElement('p');
      explanation.textContent = data.prediction === 'Hate'
        ? 'The model detected linguistic features contributing to its Hate classification.'
        : 'The model found insufficient evidence to classify this comment as Hate.';
      result.appendChild(explanation);

      if (Array.isArray(data.token_attributions)) {
        const label = document.createElement('p');
        label.textContent = 'Integrated Gradients — token contributions:';
        result.appendChild(label);

        const tokens = document.createElement('div');
        tokens.style.display = 'flex';
        tokens.style.flexWrap = 'wrap';
        tokens.style.gap = '5px';

        data.token_attributions.forEach(item => {
          const token = document.createElement('span');
          const score = Number(item.attribution);

          token.textContent = item.token;
          token.style.padding = '4px 7px';
          token.style.borderRadius = '5px';
          token.style.fontSize = '12px';
          token.style.background = score >= 0 ? '#fee2e2' : '#dcfce7';
          token.style.color = score >= 0 ? '#b91c1c' : '#15803d';
          token.title = `Attribution: ${score.toFixed(4)}`;

          tokens.appendChild(token);
        });

        result.appendChild(tokens);
      }

      const dashboard = document.createElement('a');
      dashboard.href = 'http://localhost:5173/';
      dashboard.target = '_blank';
      dashboard.textContent = 'Open detailed HateLens dashboard';
      dashboard.style.display = 'block';
      dashboard.style.marginTop = '10px';

      result.appendChild(dashboard);

      // Human feedback
      const feedbackLabel = document.createElement('p');
      feedbackLabel.textContent = 'Was this prediction correct?';
      result.appendChild(feedbackLabel);
      ['Agree', 'Disagree'].forEach(choice => {
        const feedbackButton = document.createElement('button');
        feedbackButton.textContent = choice;
        feedbackButton.type = 'button';
        feedbackButton.style.marginRight = '8px';
        feedbackButton.style.padding = '6px 12px';
        feedbackButton.style.cursor = 'pointer';

        feedbackButton.addEventListener('click', async (event) => {
          event.preventDefault();
          event.stopPropagation();

          const feedback = {
            comment: commentText,
            prediction: data.prediction,
            hate_probability: data.hate_probability,
            feedback: choice,
            platform: location.hostname,
            timestamp: new Date().toISOString()
          };

          const stored = await chrome.storage.local.get({
            hatelensFeedback: []
          });

          stored.hatelensFeedback.push(feedback);

          await chrome.storage.local.set({
            hatelensFeedback: stored.hatelensFeedback
          });

          feedbackLabel.textContent = `Feedback recorded: ${choice}`;
          feedbackButton.disabled = true;
        });

        result.appendChild(feedbackButton);
    });


    // Apply user-controlled moderation after rendering results
    const storedSettings = await chrome.storage.local.get({
      hatelensSettings: {
        mode: 'warning',
        sensitivity: 50
      }
    });

    const settings = storedSettings.hatelensSettings;
    const threshold = Number(settings.sensitivity) / 100;

    const isFlagged =
      Number(data.hate_probability) >= threshold;

    console.log("HATELENS MODERATION DEBUG", {
      commentElement,
      hateProbability: data.hate_probability,
      threshold,
      mode: settings.mode,
      isFlagged
    });

    if (settings.mode === 'highlight') {
      if (isFlagged) {
        // Red: flagged as potentially hateful
        commentElement.style.backgroundColor = '#fee2e2';
        commentElement.style.outline = '2px solid #ef4444';
      } else {
        // Green: below the selected sensitivity threshold
        commentElement.style.backgroundColor = '#dcfce7';
        commentElement.style.outline = '2px solid #22c55e';
      }

      commentElement.style.borderRadius = '5px';
    }

    if (isFlagged && settings.mode === 'warning') {
      const warning = document.createElement('p');
      warning.textContent =
        '⚠ HateLens AI warning: This comment may contain hateful content.';
      warning.style.color = '#dc2626';
      warning.style.fontWeight = 'bold';
      warning.style.fontSize = '12px';

      result.appendChild(warning);
    }

    if (isFlagged && settings.mode === 'hide') {
      const originalDisplay = commentElement.style.display;

      commentElement.style.display = 'none';

      const revealButton = document.createElement('button');
      revealButton.type = 'button';
      revealButton.textContent = 'Reveal flagged comment';
      revealButton.style.marginTop = '8px';

      revealButton.addEventListener('click', () => {
        commentElement.style.display = originalDisplay;
        revealButton.remove();
      });

      result.appendChild(revealButton);
    }


    } catch (error) {
      result.textContent = `Error: ${error.message}`;
    } finally {
      button.disabled = false;
      button.textContent = 'Analyze with HateLens';
    }
  }, true);

  wrapper.append(button, result);
  container.appendChild(wrapper);
}


function analyzeYouTubeComments() {
  document.querySelectorAll(
    'ytd-comment-thread-renderer #content-text'
  ).forEach(textElement => {
    const text = textElement.innerText.trim();

    if (!text || text.length < 3) return;

    const container =
      textElement.closest('ytd-comment-view-model') ||
      textElement.closest('ytd-comment-renderer') ||
      textElement.closest('ytd-comment-thread-renderer');

    if (!container || container.hasAttribute('data-hatelens-processed')) {
      return;
    }

    addAnalyzeButton(container, text,textElement);
  });
}

function scanComments() {
  const site = location.hostname;
  if (site.includes('youtube.com')) {
    analyzeYouTubeComments();
  }

  if (site.includes('reddit.com')) {
    analyzeRedditComments();
  }

  if (site.includes('instagram.com')) {
    analyzeInstagramComments();
  }
}

scanComments();

const observer = new MutationObserver(scanComments);

observer.observe(document.body, {
  childList: true,
  subtree: true
});
