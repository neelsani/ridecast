import React, { useState, useEffect } from "react";
import axios from "axios";
import "./index.css";

// API base URL - change this for production
const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

function App() {
  const [activeTab, setActiveTab] = useState("cancellation");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [demoResults, setDemoResults] = useState(null);
  const [apiHealth, setApiHealth] = useState(null);

  // Form states
  const [rideForm, setRideForm] = useState({
    date: new Date().toISOString().split("T")[0],
    time: "08:30:00",
    vehicle_type: "Car",
    pickup_location: "CP",
    drop_location: "Connaught Place",
    booking_value: 250.0,
    ride_distance: 8.5,
    driver_ratings: 4.2,
    customer_rating: 4.5,
    payment_method: "Digital",
    avg_vtat: 12.0,
    avg_ctat: 15.0,
    cancelled_rides_by_customer: 2,
    cancelled_rides_by_driver: 1,
  });

  const [demandForm, setDemandForm] = useState({
    pickup_location: "CP",
    hour: 8,
    day_of_week: 1,
  });

  // Check API health on component mount
  useEffect(() => {
    checkApiHealth();
  }, []);

  const checkApiHealth = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/health`);
      setApiHealth(response.data);
    } catch (err) {
      console.error("API health check failed:", err);
      setApiHealth({ status: "error", message: "API unavailable" });
    }
  };

  const handleRideFormChange = (e) => {
    const { name, value, type } = e.target;
    setRideForm((prev) => ({
      ...prev,
      [name]: type === "number" ? parseFloat(value) : value,
    }));
  };

  const handleDemandFormChange = (e) => {
    const { name, value, type } = e.target;
    setDemandForm((prev) => ({
      ...prev,
      [name]: type === "number" ? parseInt(value) : value,
    }));
  };

  const predictCancellation = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const response = await axios.post(
        `${API_BASE_URL}/predict/cancellation`,
        rideForm
      );
      setResults(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Failed to predict cancellation");
    } finally {
      setLoading(false);
    }
  };

  const predictDemand = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const response = await axios.post(
        `${API_BASE_URL}/predict/demand`,
        demandForm
      );
      setResults(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Failed to predict demand");
    } finally {
      setLoading(false);
    }
  };

  const demonstrateThreshold = async () => {
    setLoading(true);
    setError(null);
    setDemoResults(null);

    try {
      const response = await axios.get(`${API_BASE_URL}/demo/threshold`);
      setDemoResults(response.data);
    } catch (err) {
      setError(
        err.response?.data?.detail || "Failed to load threshold demonstration"
      );
    } finally {
      setLoading(false);
    }
  };

  const loadExampleData = async () => {
    try {
      if (activeTab === "cancellation") {
        const response = await axios.get(`${API_BASE_URL}/examples/ride`);
        setRideForm(response.data);
      } else {
        const response = await axios.get(`${API_BASE_URL}/examples/demand`);
        setDemandForm(response.data);
      }
    } catch (err) {
      console.error("Failed to load example data:", err);
    }
  };

  const getRiskClass = (riskLevel) => {
    switch (riskLevel?.toLowerCase()) {
      case "low":
        return "risk-low";
      case "medium":
        return "risk-medium";
      case "high":
        return "risk-high";
      default:
        return "";
    }
  };

  return (
    <div className="container">
      {/* Header */}
      <div className="header">
        <h1>🚗 RideCast</h1>
        <p>ML-Powered Ride Prediction System • 99.2% Accuracy</p>
        {apiHealth && (
          <div
            style={{
              marginTop: "15px",
              fontSize: "14px",
              color: apiHealth.status === "healthy" ? "#28a745" : "#dc3545",
            }}
          >
            API Status: {apiHealth.status}
            {apiHealth.models_loaded !== undefined &&
              ` • Models: ${apiHealth.models_loaded ? "Loaded" : "Not Loaded"}`}
          </div>
        )}
      </div>

      {/* Main Card */}
      <div className="card">
        {/* Tabs */}
        <div className="tabs">
          <button
            className={`tab ${activeTab === "cancellation" ? "active" : ""}`}
            onClick={() => setActiveTab("cancellation")}
          >
            🎯 Cancellation Prediction
          </button>
          <button
            className={`tab ${activeTab === "demand" ? "active" : ""}`}
            onClick={() => setActiveTab("demand")}
          >
            📊 Demand Forecasting
          </button>
        </div>

        {/* Cancellation Tab */}
        {activeTab === "cancellation" && (
          <div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "20px",
              }}
            >
              <h2>Predict Ride Cancellation</h2>
              <button
                type="button"
                onClick={loadExampleData}
                style={{
                  background: "none",
                  border: "2px solid #667eea",
                  color: "#667eea",
                  padding: "8px 16px",
                  borderRadius: "6px",
                  cursor: "pointer",
                }}
              >
                Load Example
              </button>
            </div>

            <form onSubmit={predictCancellation}>
              <div className="form-row">
                <div className="form-group">
                  <label>Date</label>
                  <input
                    type="date"
                    name="date"
                    value={rideForm.date}
                    onChange={handleRideFormChange}
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Time</label>
                  <input
                    type="time"
                    name="time"
                    value={rideForm.time}
                    onChange={handleRideFormChange}
                    required
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Vehicle Type</label>
                  <select
                    name="vehicle_type"
                    value={rideForm.vehicle_type}
                    onChange={handleRideFormChange}
                    required
                  >
                    <option value="Car">Car</option>
                    <option value="Auto">Auto</option>
                    <option value="Bike">Bike</option>
                  </select>
                </div>
                <div className="form-group">
                  <label>Payment Method</label>
                  <select
                    name="payment_method"
                    value={rideForm.payment_method}
                    onChange={handleRideFormChange}
                    required
                  >
                    <option value="Digital">Digital</option>
                    <option value="Cash">Cash</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Pickup Location</label>
                  <input
                    type="text"
                    name="pickup_location"
                    value={rideForm.pickup_location}
                    onChange={handleRideFormChange}
                    placeholder="e.g., CP"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Drop Location</label>
                  <input
                    type="text"
                    name="drop_location"
                    value={rideForm.drop_location}
                    onChange={handleRideFormChange}
                    placeholder="e.g., Connaught Place"
                    required
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Booking Value (₹)</label>
                  <input
                    type="number"
                    name="booking_value"
                    value={rideForm.booking_value}
                    onChange={handleRideFormChange}
                    step="0.01"
                    min="0"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Ride Distance (km)</label>
                  <input
                    type="number"
                    name="ride_distance"
                    value={rideForm.ride_distance}
                    onChange={handleRideFormChange}
                    step="0.1"
                    min="0"
                    required
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Driver Rating (1-5)</label>
                  <input
                    type="number"
                    name="driver_ratings"
                    value={rideForm.driver_ratings}
                    onChange={handleRideFormChange}
                    step="0.1"
                    min="1"
                    max="5"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Customer Rating (1-5)</label>
                  <input
                    type="number"
                    name="customer_rating"
                    value={rideForm.customer_rating}
                    onChange={handleRideFormChange}
                    step="0.1"
                    min="1"
                    max="5"
                    required
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Vehicle Time to Arrive (min) - Critical Factor!</label>
                  <input
                    type="number"
                    name="avg_vtat"
                    value={rideForm.avg_vtat}
                    onChange={handleRideFormChange}
                    step="0.5"
                    min="0"
                    placeholder="Try 35+ for high cancellation risk"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Customer Time to Arrive (min)</label>
                  <input
                    type="number"
                    name="avg_ctat"
                    value={rideForm.avg_ctat}
                    onChange={handleRideFormChange}
                    step="0.5"
                    min="0"
                    required
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Customer Cancellation History</label>
                  <input
                    type="number"
                    name="cancelled_rides_by_customer"
                    value={rideForm.cancelled_rides_by_customer}
                    onChange={handleRideFormChange}
                    min="0"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Driver Cancellation History</label>
                  <input
                    type="number"
                    name="cancelled_rides_by_driver"
                    value={rideForm.cancelled_rides_by_driver}
                    onChange={handleRideFormChange}
                    min="0"
                    required
                  />
                </div>
              </div>

              <button type="submit" className="btn" disabled={loading}>
                {loading ? "Predicting..." : "🎯 Predict Cancellation"}
              </button>
            </form>
          </div>
        )}

        {/* Demand Tab */}
        {activeTab === "demand" && (
          <div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "20px",
              }}
            >
              <h2>Predict Ride Demand</h2>
              <button
                type="button"
                onClick={loadExampleData}
                style={{
                  background: "none",
                  border: "2px solid #667eea",
                  color: "#667eea",
                  padding: "8px 16px",
                  borderRadius: "6px",
                  cursor: "pointer",
                }}
              >
                Load Example
              </button>
            </div>

            <form onSubmit={predictDemand}>
              <div className="form-row">
                <div className="form-group">
                  <label>Pickup Location</label>
                  <input
                    type="text"
                    name="pickup_location"
                    value={demandForm.pickup_location}
                    onChange={handleDemandFormChange}
                    placeholder="e.g., CP"
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Hour of Day (0-23)</label>
                  <input
                    type="number"
                    name="hour"
                    value={demandForm.hour}
                    onChange={handleDemandFormChange}
                    min="0"
                    max="23"
                    required
                  />
                </div>
              </div>

              <div className="form-group">
                <label>Day of Week</label>
                <select
                  name="day_of_week"
                  value={demandForm.day_of_week}
                  onChange={handleDemandFormChange}
                  required
                >
                  <option value={0}>Monday</option>
                  <option value={1}>Tuesday</option>
                  <option value={2}>Wednesday</option>
                  <option value={3}>Thursday</option>
                  <option value={4}>Friday</option>
                  <option value={5}>Saturday</option>
                  <option value={6}>Sunday</option>
                </select>
              </div>

              <button type="submit" className="btn" disabled={loading}>
                {loading ? "Predicting..." : "📊 Predict Demand"}
              </button>
            </form>
          </div>
        )}

        {/* Loading */}
        {loading && (
          <div className="loading">
            <div className="loading-spinner"></div>
            <p>Running ML prediction...</p>
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="error">
            <strong>Error:</strong> {error}
          </div>
        )}

        {/* Results */}
        {results && (
          <div className="results">
            <h3>Prediction Results</h3>

            {results.cancellation_probability !== undefined && (
              <>
                <div className="result-item">
                  <span className="result-label">
                    Cancellation Probability:
                  </span>
                  <span
                    className={`result-value ${getRiskClass(
                      results.risk_level
                    )}`}
                  >
                    {(results.cancellation_probability * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="result-item">
                  <span className="result-label">Risk Level:</span>
                  <span
                    className={`result-value ${getRiskClass(
                      results.risk_level
                    )}`}
                  >
                    {results.risk_level}
                  </span>
                </div>

                <div className="result-item">
                  <span className="result-label">Prediction:</span>
                  <span
                    className={`result-value ${
                      results.binary_prediction === "Will Cancel"
                        ? "risk-high"
                        : "risk-low"
                    }`}
                  >
                    {results.binary_prediction}
                  </span>
                </div>

                {results.key_factors &&
                  Object.keys(results.key_factors).length > 0 && (
                    <div className="key-factors">
                      <h4>Key Factors</h4>
                      {Object.entries(results.key_factors).map(
                        ([key, value]) => (
                          <div key={key} className="factor-item">
                            <strong>
                              {key.replace("_", " ").toUpperCase()}:
                            </strong>{" "}
                            {value}
                          </div>
                        )
                      )}
                    </div>
                  )}
              </>
            )}

            {results.predicted_demand !== undefined && (
              <>
                <div className="result-item">
                  <span className="result-label">Predicted Demand:</span>
                  <span className="result-value">
                    {results.predicted_demand.toFixed(2)} rides
                  </span>
                </div>

                <div className="result-item">
                  <span className="result-label">Demand Level:</span>
                  <span
                    className={`result-value ${getRiskClass(
                      results.demand_level
                    )}`}
                  >
                    {results.demand_level}
                  </span>
                </div>
              </>
            )}
          </div>
        )}

        {/* Threshold Demonstration */}
        <div className="demo-section">
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "15px",
            }}
          >
            <h3>🎯 Discover the 35-Minute Threshold</h3>
            <button
              onClick={demonstrateThreshold}
              disabled={loading}
              style={{
                background: "#ffc107",
                color: "#333",
                border: "none",
                padding: "10px 20px",
                borderRadius: "6px",
                cursor: "pointer",
                fontWeight: "600",
              }}
            >
              Run Demo
            </button>
          </div>
          <p>
            See how our model discovered that customer patience drops sharply at
            35 minutes wait time!
          </p>

          {demoResults && (
            <div className="demo-results">
              {demoResults.map((result, index) => (
                <div key={index} className="demo-card">
                  <h4>{result.key_factors.scenario}</h4>
                  <div style={{ margin: "15px 0" }}>
                    <div
                      style={{
                        fontSize: "24px",
                        fontWeight: "bold",
                        color: getRiskClass(result.risk_level).includes("low")
                          ? "#28a745"
                          : "#dc3545",
                      }}
                    >
                      {(result.cancellation_probability * 100).toFixed(1)}%
                    </div>
                    <div style={{ fontSize: "14px", color: "#666" }}>
                      {result.binary_prediction}
                    </div>
                  </div>
                  {result.key_factors.wait_time && (
                    <div
                      style={{
                        fontSize: "14px",
                        background: "#f8f9fa",
                        padding: "8px",
                        borderRadius: "4px",
                      }}
                    >
                      {result.key_factors.wait_time}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <div
        style={{
          textAlign: "center",
          color: "white",
          opacity: 0.8,
          marginTop: "40px",
        }}
      >
        <p>
          Built with ❤️ using PyTorch • Achieving 99.2% accuracy on 150K+ real
          rides
        </p>
        <p style={{ fontSize: "14px", marginTop: "10px" }}>
          Discovered critical business insight: 35-minute wait time threshold
        </p>
      </div>
    </div>
  );
}

export default App;
