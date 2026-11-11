
const API_URL = 'http://127.0.0.1:8000'

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type !== 'HATELENS_ANALYZE') {
    return
  }

  analyzeComment(message.comment)
    .then((result) => sendResponse({ success: true, data: result }))
    .catch((error) => {
      sendResponse({
        success: false,
        error: error.message || 'Unable to connect to HateLens AI.'
      })
    })

  return true
})

async function analyzeComment(comment) {
  const response = await fetch(`${API_URL}/explain`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({ comment })
  })

  if (!response.ok) {
    throw new Error(`HateLens API returned ${response.status}`)
  }

  return await response.json()
}

// Allow HateLens dashboard to retrieve extension analytics
chrome.runtime.onMessageExternal.addListener(
  (message, sender, sendResponse) => {

    if (
      sender.origin !== 'http://localhost:5173' &&
      sender.origin !== 'http://127.0.0.1:5173'
    ) {
      return;
    }
    
    if (message.type === 'HATELENS_SAVE_REVIEW') {
      const review = message.review;

      if (!review || !review.original_timestamp || !review.reviewer_decision) {
        sendResponse({
          success: false,
          error: 'Invalid review data'
        });
        return;
      }

      chrome.storage.local.get(
        { hatelensReviews: [] },
        (data) => {
          const reviews = data.hatelensReviews || [];

          reviews.push(review);

          chrome.storage.local.set(
            { hatelensReviews: reviews },
            () => {
              sendResponse({ success: true });
            }
          );
        }
      );

      return true;
    }


    if (message.type === 'HATELENS_GET_ANALYTICS') {
      chrome.storage.local.get(
        ['hatelensHistory', 'hatelensFeedback', 'hatelensReviews'],
        (data) => {
          sendResponse({
            success: true,
            history: data.hatelensHistory || [],
            feedback: data.hatelensFeedback || [],
            reviews: data.hatelensReviews || []
          });
        }
      );

      return true;
    }
  }
);