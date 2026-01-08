// App.jsx (replace your current file)
import React, { useState } from "react";

export default function App() {
  const [refFile, setRefFile] = useState(null);
  const [qryFile, setQryFile] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function handleVerify() {
    setError(null);
    setResult(null);

    if (!refFile || !qryFile) {
      setError("Please select both reference and query images.");
      return;
    }

    setBusy(true);
    try {
      const fd = new FormData();
      fd.append("ref", refFile);
      fd.append("query", qryFile);

      console.log("Sending /api/verify POST, ref:", refFile.name, "qry:", qryFile.name);

      const res = await fetch("/api/verify", { method: "POST", body: fd });

      console.log("HTTP status:", res.status, res.statusText);

      // Try parse JSON (catch non-JSON)
      let json;
      try { json = await res.json(); }
      catch (e) {
        const txt = await res.text();
        console.error("Response not JSON:", txt);
        throw new Error("Server returned non-JSON response: " + txt);
      }

      console.log("Response JSON:", json);

      if (!res.ok) {
        // server returned 4xx/5xx with JSON error
        const msg = json && (json.error || JSON.stringify(json)) || `HTTP ${res.status}`;
        throw new Error(msg);
      }

      // Expecting {distance, threshold, label}
      if (json && typeof json.distance !== "undefined" && typeof json.label !== "undefined") {
        setResult(json);
      } else {
        throw new Error("Unexpected JSON shape: " + JSON.stringify(json));
      }
    } catch (err) {
      console.error("Verify error:", err);
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ padding: 24, fontFamily: "Arial, sans-serif" }}>
      <h1>Signature Verification</h1>

      <div>
        <label>Reference Signature: </label>
        <input type="file" accept="image/*" onChange={e => setRefFile(e.target.files[0])} />
      </div>

      <div style={{ marginTop: 8 }}>
        <label>Query Signature: </label>
        <input type="file" accept="image/*" onChange={e => setQryFile(e.target.files[0])} />
      </div>

      <div style={{ marginTop: 12 }}>
        <button onClick={handleVerify} disabled={busy} style={{ padding: "8px 14px", background: "#0b75d1", color: "white", border: "none", borderRadius: 6 }}>
          {busy ? "Verifying..." : "Verify"}
        </button>
      </div>

      <div style={{ marginTop: 18 }}>
        <strong>Result:</strong>
        {error && <div style={{ color: "crimson", marginTop: 8 }}>{error}</div>}

        {result && (
          <div style={{ marginTop: 8, padding: 12, borderRadius: 8, background: "#f3f6ff" }}>
            <div><strong>Decision:</strong> <span style={{ color: result.label === "REAL" ? "green" : "darkred" }}>{result.label}</span></div>
            <div><strong>Distance:</strong> {result.distance}</div>
            <div><strong>Threshold:</strong> {result.threshold}</div>
            <div style={{ marginTop: 8, color: "#555" }}>{ result.label === "REAL" ? "Signatures likely match (genuine)." : "Signatures differ (possible forgery)." }</div>
          </div>
        )}
      </div>

      <div style={{ marginTop: 10, color: "#888" }}>
        (Open DevTools Console & Network to see request/response details)
      </div>
    </div>
  );
}
