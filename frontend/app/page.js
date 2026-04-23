"use client";

import { useEffect, useMemo, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";
const SPECIALTY_OPTIONS = [
  { value: "Primary Care", label: "Primary Care" },
  { value: "Cardiology", label: "Cardiology (Heart Specialist)" },
  { value: "Dermatology", label: "Dermatology (Skin Specialist)" },
  { value: "Endocrinology", label: "Endocrinology (Diabetes/Hormones)" },
  { value: "Neurology", label: "Neurology" },
  { value: "Orthopedics", label: "Orthopedics" },
  { value: "Pediatrics", label: "Pediatrics" }
];
const PLAN_OPTIONS = [
  { value: "ppo", label: "PPO" },
  { value: "hmo", label: "HMO" },
  { value: "epo", label: "EPO" }
];
const FALLBACK_LOCATIONS = [
  {
    state: "TX",
    name: "Texas",
    cities: ["Houston", "San Antonio", "Dallas", "Austin", "Fort Worth", "El Paso", "Arlington", "Corpus Christi", "Plano", "Lubbock", "Laredo", "Irving", "Frisco", "McKinney", "Garland"]
  }
];

export default function Page() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [qaData, setQaData] = useState(null);

  const [specialty, setSpecialty] = useState("Primary Care");
  const [memberCity, setMemberCity] = useState("Frisco");
  const [memberState, setMemberState] = useState("TX");
  const [memberPlan, setMemberPlan] = useState("ppo");
  const [maxCopay, setMaxCopay] = useState("");
  const [networkOnly, setNetworkOnly] = useState(true);
  const [newPatientsOnly, setNewPatientsOnly] = useState(false);
  const [telehealthRequired, setTelehealthRequired] = useState(false);
  const [recLoading, setRecLoading] = useState(false);
  const [recError, setRecError] = useState("");
  const [recData, setRecData] = useState(null);
  const [locations, setLocations] = useState(FALLBACK_LOCATIONS);

  const canAsk = useMemo(() => question.trim().length > 3, [question]);
  const canRecommend = useMemo(
    () => specialty.trim() && memberCity.trim() && memberState.trim() && memberPlan.trim(),
    [specialty, memberCity, memberState, memberPlan]
  );
  const selectedStateCities = useMemo(
    () => locations.find((item) => item.state === memberState)?.cities || [],
    [locations, memberState]
  );

  useEffect(() => {
    async function loadLocations() {
      try {
        const res = await fetch(`${API_BASE}/locations`);
        if (!res.ok) {
          return;
        }
        const payload = await res.json();
        if (payload.states?.length) {
          setLocations(payload.states);
        }
      } catch {
        // Keep fallback Texas options if backend is not available yet.
      }
    }

    loadLocations();
  }, []);

  function updateState(nextState) {
    const nextCities = locations.find((item) => item.state === nextState)?.cities || [];
    setMemberState(nextState);
    setMemberCity(nextCities[0] || "");
  }

  async function ask() {
    setLoading(true);
    setError("");
    setQaData(null);
    try {
      const res = await fetch(`${API_BASE}/qa`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 5 })
      });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({}));
        throw new Error(payload.detail || `Request failed with ${res.status}`);
      }
      const payload = await res.json();
      setQaData(payload);
    } catch (e) {
      setError(
        `${e.message || "Unknown error"}. Check backend is running at ${API_BASE} and /ingest was executed.`
      );
    } finally {
      setLoading(false);
    }
  }

  async function recommend() {
    setRecLoading(true);
    setRecError("");
    setRecData(null);
    try {
      const body = {
        specialty,
        member_city: memberCity,
        member_state: memberState,
        member_plan: memberPlan.toLowerCase(),
        top_k: 5,
        in_network_only: networkOnly,
        accepting_new_patients_only: newPatientsOnly,
        telehealth_required: telehealthRequired
      };
      if (maxCopay.trim()) {
        body.max_copay = Number(maxCopay);
      }

      const res = await fetch(`${API_BASE}/recommend-physician`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({}));
        throw new Error(payload.detail || `Request failed with ${res.status}`);
      }
      setRecData(await res.json());
    } catch (e) {
      setRecError(`${e.message || "Unknown error"}. Confirm backend is running at ${API_BASE}.`);
    } finally {
      setRecLoading(false);
    }
  }

  return (
    <main className="container">
      <section className="hero card">
        <h1>Member Physician Finder</h1>
        <p>Find in-network physicians by specialty, location, plan coverage, copay, language support, and visit options.</p>
        <div className="grid-2">
          <label>
            Specialty
            <select value={specialty} onChange={(e) => setSpecialty(e.target.value)}>
              {SPECIALTY_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Member Plan
            <select value={memberPlan} onChange={(e) => setMemberPlan(e.target.value)}>
              {PLAN_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            State
            <select value={memberState} onChange={(e) => updateState(e.target.value)}>
              {locations.map((item) => (
                <option key={item.state} value={item.state}>
                  {item.name} ({item.state})
                </option>
              ))}
            </select>
          </label>
          <label>
            City
            <select value={memberCity} onChange={(e) => setMemberCity(e.target.value)}>
              {selectedStateCities.map((city) => (
                <option key={city} value={city}>
                  {city}
                </option>
              ))}
            </select>
            <span className="hint">If your city is not listed, choose the closest available city in your state.</span>
          </label>
          <label>
            Max Copay (optional)
            <input value={maxCopay} onChange={(e) => setMaxCopay(e.target.value)} />
          </label>
        </div>
        <div className="checks">
          <label>
            <input type="checkbox" checked={networkOnly} onChange={(e) => setNetworkOnly(e.target.checked)} />
            In-network only
          </label>
          <label>
            <input type="checkbox" checked={newPatientsOnly} onChange={(e) => setNewPatientsOnly(e.target.checked)} />
            Accepting new patients only
          </label>
          <label>
            <input type="checkbox" checked={telehealthRequired} onChange={(e) => setTelehealthRequired(e.target.checked)} />
            Telehealth required
          </label>
        </div>
        <div className="actions">
          <button type="button" onClick={recommend} disabled={!canRecommend || recLoading}>
            {recLoading ? "Finding..." : "Find Physicians"}
          </button>
        </div>
        {recError ? <p className="error">{recError}</p> : null}
      </section>

      {recData ? (
        <section className="card">
          <h2>Recommendations</h2>
          {recData.recommendations?.length ? (
            <ul className="result-list">
              {recData.recommendations.map((r) => (
                <li className="result-card" key={r.provider_id}>
                  <div className="result-topline">
                    <strong>{r.name}</strong>
                    <span className="score-pill">Score {r.match_score}</span>
                  </div>
                  <p className="result-meta">
                    {r.specialty} | {r.location} | {r.distance_miles} mi away
                  </p>
                  <div className="result-grid">
                    <span>Rating: {r.rating}/5</span>
                    <span>Copay: ${r.copay}</span>
                    <span>Coverage: {r.plan_coverage_percent}%</span>
                    <span>Est. member cost: ${r.estimated_member_cost}</span>
                    <span>{r.accepting_new_patients ? "Accepting new patients" : "Not accepting new patients"}</span>
                    <span>{r.telehealth_enabled ? "Telehealth enabled" : "Telehealth unavailable"}</span>
                    <span>Languages: {r.languages || "English"}</span>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p>No matches found for your filters.</p>
          )}
        </section>
      ) : null}

      <section className="card">
        <h2>Policy QA</h2>
        <p>Ask policy, cost, or provider-directory questions. Policy answers include citations when document evidence is found.</p>
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Examples: Which doctor speaks Spanish? What is my MRI cost? Which cardiologist accepts new patients? What is our telehealth follow-up policy?"
          rows={5}
        />
        <div className="actions">
          <button type="button" onClick={ask} disabled={!canAsk || loading}>
            {loading ? "Asking..." : "Ask /qa"}
          </button>
        </div>
        {error ? <p className="error">{error}</p> : null}
      </section>

      {qaData ? (
        <section className="card">
          <h2>QA Answer</h2>
          <pre>{qaData.answer}</pre>
          <h3>Guardrail Flags</h3>
          {qaData.guardrail_flags?.length ? (
            <ul>
              {qaData.guardrail_flags.map((f) => (
                <li key={f}>{f}</li>
              ))}
            </ul>
          ) : (
            <p>None</p>
          )}
          <h3>Citations</h3>
          {qaData.citations?.length ? (
            <ul>
              {qaData.citations.map((c) => (
                <li key={c.chunk_id}>
                  <strong>{c.source}</strong> | {c.chunk_id} | score={c.score}
                </li>
              ))}
            </ul>
          ) : (
            <p>No citations returned.</p>
          )}
        </section>
      ) : null}
    </main>
  );
}
