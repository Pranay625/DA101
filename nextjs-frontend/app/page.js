'use client';
import { useState } from 'react';
import axios from 'axios';
import './globals.css';

export default function Home() {
  const [form, setForm] = useState({
    Pregnancies: 3, Glucose: 120, BloodPressure: 72, SkinThickness: 23,
    Insulin: 85, BMI: 30.0, DiabetesPedigreeFunction: 0.470, Age: 33
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [tab, setTab] = useState('result');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:5000';
      const res = await axios.post(`${apiUrl}/api/predict`, form);
      setResult(res.data);
    } catch (error) {
      alert('Backend not running. Start: cd backend && python app.py');
    }
    setLoading(false);
  };

  const getRecs = () => {
    const r = [];
    if (form.Glucose > 140) r.push('High glucose — reduce sugar, increase activity');
    if (form.BMI > 30) r.push('High BMI — balanced diet and exercise');
    if (form.Age > 45) r.push('Age factor — regular check-ups');
    if (result?.prediction === 1) r.push('High risk — consult doctor');
    return r.length ? r : ['Maintain healthy lifestyle'];
  };

  const fields = [
    { name: 'Pregnancies', min: 0, max: 17, step: 1, decimals: 0 },
    { name: 'Glucose', min: 0, max: 200, step: 1, decimals: 0, unit: 'mg/dL' },
    { name: 'BloodPressure', min: 0, max: 122, step: 1, decimals: 0, unit: 'mm Hg' },
    { name: 'SkinThickness', min: 0, max: 99, step: 1, decimals: 0, unit: 'mm' },
    { name: 'Insulin', min: 0, max: 846, step: 1, decimals: 0, unit: 'mu U/ml' },
    { name: 'BMI', min: 0, max: 67.1, step: 0.1, decimals: 1 },
    { name: 'DiabetesPedigreeFunction', min: 0.078, max: 2.420, step: 0.001, decimals: 3 },
    { name: 'Age', min: 21, max: 81, step: 1, decimals: 0, unit: 'years' }
  ];

  return (
    <div className="app">
      <div className="particles"></div>
      <header>
        <div className="logo">🩸</div>
        <h1>Diabetes Risk Analyzer</h1>
        <p>by Pranay Rajesh | v2.0</p>
      </header>
      
      <div className="tagline">AI-powered risk assessment using XGBoost + SHAP</div>
      <div className="disclaimer">⚠️ Educational tool only. Not medical diagnosis. Consult a doctor.</div>

      <div className="container">
        <aside className="sidebar glass">
          <h2>📋 Health Metrics</h2>
          <form onSubmit={handleSubmit}>
            {fields.map(({ name, min, max, step, decimals, unit }) => (
              <label key={name} className="input-group">
                <span className="label-text">{name.replace(/([A-Z])/g, ' $1').trim()}</span>
                <div className="slider-container">
                  <input 
                    type="range" 
                    min={min}
                    max={max}
                    step={step}
                    value={form[name]}
                    onChange={(e) => setForm({...form, [name]: parseFloat(e.target.value)})}
                  />
                  <div className="slider-track"></div>
                </div>
                <span className="value-display">
                  {form[name].toFixed(decimals)} {unit || ''}
                </span>
              </label>
            ))}
            <button type="submit" disabled={loading} className="submit-btn">
              {loading ? (
                <><span className="spinner"></span> Analyzing...</>
              ) : (
                <>🔍 Predict My Risk</>
              )}
            </button>
          </form>
        </aside>

        <main className="main glass">
          {result ? (
            <>
              <div className="tabs">
                {[
                  { id: 'result', icon: '📊', label: 'Risk Result' },
                  { id: 'explanation', icon: '🔍', label: 'Explanation' },
                  { id: 'recommendations', icon: '💡', label: 'Tips' },
                  { id: 'about', icon: 'ℹ️', label: 'About' }
                ].map(({ id, icon, label }) => (
                  <button 
                    key={id}
                    className={tab === id ? 'active' : ''} 
                    onClick={() => setTab(id)}
                  >
                    {icon} {label}
                  </button>
                ))}
              </div>

              <div className="content">
                {tab === 'result' && (
                  <div className="fade-in">
                    <h2>Your Diabetes Risk</h2>
                    <div className="metric-card">
                      <div className="metric-icon">{result.prediction === 1 ? '⚠️' : '✅'}</div>
                      <div className="metric-label">Risk Probability</div>
                      <div className="metric-value">{(result.probability * 100).toFixed(1)}%</div>
                      <div className={`badge ${result.risk_level.toLowerCase()}`}>
                        {result.risk_level} Risk
                      </div>
                    </div>
                    <div className={`alert ${result.prediction === 1 ? 'error' : 'success'}`}>
                      {result.prediction === 1 ? '⚠️ High Risk Detected' : '✅ Low Risk'}
                    </div>
                  </div>
                )}

                {tab === 'explanation' && (
                  <div className="fade-in">
                    <h3>How each value affects risk</h3>
                    <p className="info-text">🔵 Blue = Lowers risk | 🔴 Red = Raises risk</p>
                    <div className="plot-container">
                      <img src={`data:image/png;base64,${result.waterfall_plot}`} alt="SHAP" className="plot" />
                    </div>
                    <h3>Your values vs. average</h3>
                    <div className="plot-container">
                      <img src={`data:image/png;base64,${result.comparison_plot}`} alt="Comparison" className="plot" />
                    </div>
                  </div>
                )}

                {tab === 'recommendations' && (
                  <div className="fade-in">
                    <h3>Personalized Recommendations</h3>
                    <div className="recs-grid">
                      {getRecs().map((r, i) => (
                        <div key={i} className="rec-card">
                          <div className="rec-icon">💊</div>
                          <div className="rec-text">{r}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {tab === 'about' && (
                  <div className="fade-in">
                    <h3>About This Tool</h3>
                    <div className="about-grid">
                      <div className="about-card">
                        <div className="about-icon">🤖</div>
                        <h4>Machine Learning</h4>
                        <p>XGBoost with SHAP explainability on Pima Indians Diabetes Dataset</p>
                      </div>
                      <div className="about-card">
                        <div className="about-icon">🎯</div>
                        <h4>Accuracy</h4>
                        <p>~83% prediction accuracy with cross-validation</p>
                      </div>
                      <div className="about-card">
                        <div className="about-icon">⚡</div>
                        <h4>Tech Stack</h4>
                        <p>Next.js 13, Flask, XGBoost, SHAP, Matplotlib</p>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">📊</div>
              <h3>Ready to Analyze</h3>
              <p>Adjust your health metrics and click "Predict My Risk" to see results</p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
