import { useEffect, useState } from 'react';
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [comment, setComment] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [analytics, setAnalytics] = useState(null);
  const [analyticsError, setAnalyticsError] = useState('');

  useEffect(() => {
    if (!window.chrome?.runtime?.sendMessage) {
      setAnalyticsError('Chrome extension connection unavailable.');
      return;
    }

    chrome.runtime.sendMessage(
      'jiaofjelcapkamnjeagnaljmeinddglf',
      { type: 'HATELENS_GET_ANALYTICS' },
      (response) => {
        if (chrome.runtime.lastError) {
          setAnalyticsError(chrome.runtime.lastError.message);
          return;
        }

        if (response?.success) {
          console.log('HateLens feedback:', response.feedback);
          console.log('HateLens saved reviews:', response.reviews);
          setAnalytics(response);
          setReviewDecisions(response.reviews || []);
        } else {
          setAnalyticsError('Unable to load analytics.');
        }
      }
    );
  }, []);

  const detectHate = async () => {
    if (!comment.trim()) {
      setError('Please enter a comment first.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${API_URL}/explain`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ comment: comment.trim() })
      })

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}))
        throw new Error(errorData.detail || `API error: ${response.status}`)
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      console.error(err)
      setError(
        err.message || 'Could not connect to HateLens AI. Check whether the FastAPI server is running.'
      )
    } finally {
      setLoading(false)
    }
  }
  
  const handleReview = (item, decision) => {
    const review = {
      comment: item.comment,
      original_prediction: item.prediction,
      reviewer_decision: decision,
      platform: item.platform,
      original_timestamp: item.timestamp,
      reviewed_at: new Date().toISOString()
    };

    chrome.runtime.sendMessage(
      'jiaofjelcapkamnjeagnaljmeinddglf',
      {
        type: 'HATELENS_SAVE_REVIEW',
        review
      },
      (response) => {
        if (chrome.runtime.lastError) {
          console.error(chrome.runtime.lastError.message);
          return;
        }

        if (!response?.success) {
          console.error(response?.error || 'Review could not be saved');
          return;
        }

        setReviewDecisions(previous => [...previous, review]);
      }
    );
  };

  const isHate = result?.predicted_class === 1

  const history = analytics?.history || [];
  const feedback = analytics?.feedback || [];

  const totalAnalyzed = history.length;

  const hateCount = history.filter(
    item => item.prediction === 'Hate'
  ).length;

  const notHateCount = history.filter(
    item => item.prediction === 'Not Hate'
  ).length;

  const platformStats = history.reduce((stats, item) => {
    const platform = item.platform || 'Unknown';
    stats[platform] = (stats[platform] || 0) + 1;
    return stats;
  }, {});

  const agreeCount = feedback.filter(
    item => item.feedback === 'Agree'
  ).length;

  const disagreeCount = feedback.filter(
    item => item.feedback === 'Disagree'
  ).length;

  const [reviewDecisions, setReviewDecisions] = useState([]);

  const disputedItems = feedback.filter(
    item => item.feedback === 'Disagree'
  );

  const pendingReviews = disputedItems.filter(
    item => !reviewDecisions.some(
      decision => decision.original_timestamp === item.timestamp
    )
  );

  console.log('DISPUTED ITEMS:', disputedItems.map(item => ({
    comment: item.comment,
    timestamp: item.timestamp
  })));

  console.log('SAVED REVIEW IDS:', reviewDecisions.map(item => ({
    comment: item.comment,
    original_timestamp: item.original_timestamp,
    decision: item.reviewer_decision
  })));

  console.log('PENDING COUNT:', pendingReviews.length);

  const maxAttribution = result?.token_attributions?.length
    ? Math.max(
        ...result.token_attributions.map(item =>
          Math.abs(item.attribution)
        ),
        0.000001
      )
    : 1

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">H</div>
          <span>HateLens<span className="brand-ai"> AI</span></span>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          AI Engine
        </div>
      </header>

      <main className="main">
        <section className="analytics-section">
          <div className="section-heading">
            <div>
              <h2>HateLens Analytics</h2>
              <p>Live statistics collected from browser analysis.</p>
            </div>
            <span className="model-tag">EXTENSION DATA</span>
          </div>

          {analyticsError && (
            <p className="error-message">{analyticsError}</p>
          )}

          {!analytics && !analyticsError && (
            <p>Loading analytics...</p>
          )}

          {analytics && (
            <>
              <div className="analytics-grid">
                <div className="analytics-card">
                  <span>Total Analyzed</span>
                  <strong>{totalAnalyzed}</strong>
                </div>

                <div className="analytics-card">
                  <span>Hate Detected</span>
                  <strong>{hateCount}</strong>
                </div>

                <div className="analytics-card">
                  <span>Not Hate</span>
                  <strong>{notHateCount}</strong>
                </div>

                <div className="analytics-card">
                  <span>Human Feedback</span>
                  <strong>{feedback.length}</strong>
                </div>
              </div>

              <div className="analytics-grid">
                <div className="analytics-card">
                  <span>Agree</span>
                  <strong>{agreeCount}</strong>
                </div>

                <div className="analytics-card">
                  <span>Disagree</span>
                  <strong>{disagreeCount}</strong>
                </div>
              </div>

              <div className="analytics-card platform-card">
                <h3>Platform-wise Analysis</h3>

                {Object.entries(platformStats).length === 0 ? (
                  <p>No platform data yet. Analyze comments using the extension.</p>
                ) : (
                  Object.entries(platformStats).map(([platform, count]) => (
                    <div className="platform-row" key={platform}>
                      <span>{platform}</span>
                      <strong>{count}</strong>
                    </div>
                  ))
                )}
              </div>
            </>
          )}
        </section>
        
        <section className="analytics-section">
          <div className="section-heading">
            <div>
              <h2>Human Review Queue</h2>
              <p>Review predictions disputed by users.</p>
            </div>
            <span className="model-tag">HUMAN-IN-THE-LOOP</span>
          </div>

          <div className="analytics-grid">
            <div className="analytics-card">
              <span>Pending Reviews</span>
              <strong>{pendingReviews.length}</strong>
            </div>

            <div className="analytics-card">
              <span>Completed Reviews</span>
              <strong>{reviewDecisions.length}</strong>
            </div>
          </div>

          {pendingReviews.length === 0 ? (
            <p>No disputed predictions waiting for review.</p>
          ) : (
            pendingReviews.map((item, index) => (
              <div className="analytics-card" key={`${item.timestamp}-${index}`}>
                <p><strong>Comment:</strong> {item.comment}</p>
                <p><strong>Model prediction:</strong> {item.prediction}</p>
                <p>
                  <strong>Hate probability:</strong>{' '}
                  {(item.hate_probability * 100).toFixed(2)}%
                </p>
                <p><strong>Platform:</strong> {item.platform}</p>
                <p><strong>Submitted:</strong> {new Date(item.timestamp).toLocaleString()}</p>

                <div className="review-actions">
                  <button
                    onClick={() => handleReview(item, 'Hate')}
                  >
                    Confirm Hate
                  </button>

                  <button
                    onClick={() => handleReview(item, 'Not Hate')}
                  >
                    Confirm Not Hate
                  </button>
                </div>
              </div>
            ))
          )}
        </section>


        <section className="hero-section">
          <div className="eyebrow">AI-POWERED CONTENT ANALYSIS</div>

          <h1>
            See the hate.<br />
            <span>Understand the impact.</span>
          </h1>

          <p>
            An explainable hate speech detection framework
            designed to identify harmful language in online content.
          </p>
        </section>

        <section className="analyzer">
          <div className="section-heading">
            <div>
              <h2>Comment Analyzer</h2>
              <p>Enter a comment to analyze its content.</p>
            </div>

            <span className="model-tag">DistilBERT</span>
          </div>

          <textarea
            value={comment}
            onChange={(e) => {
              setComment(e.target.value)
              setError('')
            }}
            placeholder="Paste a social media comment here..."
            maxLength={5000}
          />

          <div className="input-footer">
            <span>{comment.length}/5000 characters</span>

            <button
              onClick={() => {
                setComment('')
                setResult(null)
                setError('')
              }}
            >
              Clear
            </button>
          </div>

          <button
            className="analyze-button"
            onClick={detectHate}
            disabled={loading}
          >
            {loading ? 'Analyzing...' : 'Analyze Comment →'}
          </button>

          {error && <div className="error-message">{error}</div>}

          {result && (
            <div className={`result-card ${isHate ? 'hate' : 'safe'}`}>
              <div className="result-top">
                <div>
                  <span className="result-label">DETECTION RESULT</span>
                  <h2>{result.prediction}</h2>
                </div>

                <div className="result-icon">
                  {isHate ? '!' : '✓'}
                </div>
              </div>

              <div className="confidence">
                <div className="confidence-heading">
                  <span>Hate probability</span>
                  <strong>
                    {(result.hate_probability * 100).toFixed(2)}%
                  </strong>
                </div>

                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${result.hate_probability * 100}%`
                    }}
                  />
                </div>
              </div>

              <div className="result-details">
                <div>
                  <span>Not Hate</span>
                  <strong>
                    {(result.not_hate_probability * 100).toFixed(2)}%
                  </strong>
                </div>

                <div>
                  <span>Model</span>
                  <strong>{result.model}</strong>
                </div>
              </div>

              {/* Integrated Gradients Explanation */}
              <div
                style={{
                  marginTop: '28px',
                  paddingTop: '22px',
                  borderTop: '1px solid rgba(255,255,255,0.12)'
                }}
              >
                <span className="result-label">
                  EXPLAINABLE AI
                </span>

                <h3 style={{ margin: '8px 0' }}>
                  Token-Level Explanation
                </h3>

                <p style={{ fontSize: '13px', opacity: 0.8 }}>
                  Integrated Gradients identifies how each token
                  contributes to the model's Hate-class score.
                </p>

                <div
                  style={{
                    display: 'flex',
                    gap: '16px',
                    flexWrap: 'wrap',
                    margin: '16px 0'
                  }}
                >
                  <span style={{ fontSize: '12px' }}>
                    <span style={{ color: '#ff7777' }}>●</span>
                    {' '}Pushes towards Hate
                  </span>

                  <span style={{ fontSize: '12px' }}>
                    <span style={{ color: '#63d6a0' }}>●</span>
                    {' '}Pushes away from Hate
                  </span>
                </div>

                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: '10px',
                    marginTop: '18px'
                  }}
                >
                  {result.token_attributions?.map((item) => {
                    const positive = item.attribution > 0
                    const intensity =
                      Math.abs(item.attribution) / maxAttribution

                    return (
                      <div
                        key={`${item.position}-${item.token}`}
                        title={`Attribution: ${item.attribution}`}
                        style={{
                          padding: '9px 12px',
                          borderRadius: '8px',
                          border: `1px solid ${
                            positive ? '#ff7777' : '#63d6a0'
                          }`,
                          background: positive
                            ? `rgba(255, 90, 90, ${0.08 + intensity * 0.2})`
                            : `rgba(70, 210, 145, ${0.08 + intensity * 0.2})`,
                          color: positive ? '#ff9999' : '#75e0ae',
                          fontSize: '14px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '4px'
                        }}
                      >
                        <strong>
                          {item.token.replace(/^##/, '')}
                        </strong>

                        <span style={{ fontSize: '10px' }}>
                          {item.attribution > 0 ? '+' : ''}
                          {item.attribution.toFixed(4)}
                        </span>
                      </div>
                    )
                  })}
                </div>

                <div
                  style={{
                    marginTop: '22px',
                    fontSize: '12px',
                    opacity: 0.75,
                    lineHeight: 1.7
                  }}
                >
                  <div>
                    Method: {result.explanation_method}
                  </div>

                  <div>
                    Integration steps: {result.integration_steps}
                  </div>

                  <div>
                    Convergence delta: {result.convergence_delta}
                  </div>
                </div>
              </div>

              <p className="disclaimer">
                This is an AI-generated classification, not a definitive
                judgement. Token attributions show model behaviour and
                should not be treated as proof of intent. Context and
                human review may be necessary.
              </p>
            </div>
          )}
        </section>

        <footer>
          <span>HateLens AI</span>
          <span>Hate Speech Detection Project Based on TARGE · 2026</span>
        </footer>
      </main>
    </div>
  )
}

export default App
