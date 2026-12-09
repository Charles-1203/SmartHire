import { analyzeResume, matchResume } from "./services/api";
import { useState } from "react";
import {
  FileText,
  Upload,
  Target,
  Brain,
  GraduationCap,
  LayoutDashboard,
  LoaderCircle,
  CheckCircle,
  AlertCircle,
  Sparkles,
  BriefcaseBusiness,
  Trash2,
} from "lucide-react";

import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [jobDescription, setJobDescription] = useState("");
  const [analysis, setAnalysis] = useState(null);
  const [match, setMatch] = useState(null);
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("dashboard");

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0];

    if (!selectedFile) return;

    const validExtension = /\.(pdf|docx)$/i.test(selectedFile.name);

    if (!validExtension) {
      setError("Please upload a PDF or DOCX resume.");
      setFile(null);
      return;
    }

    if (selectedFile.size > 5 * 1024 * 1024) {
      setError("Resume size must not exceed 5 MB.");
      setFile(null);
      return;
    }

    setError("");
    setFile(selectedFile);
    setAnalysis(null);
    setMatch(null);
  };

  const handleAnalysis = async () => {
    if (!file) {
      setError("Please upload your resume first.");
      return;
    }

    try {
      setError("");
      setLoading("analysis");
      setActiveTab("analysis");

      const result = await analyzeResume(file);
      setAnalysis(result);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Resume analysis failed. Check whether the backend is running."
      );
    } finally {
      setLoading("");
    }
  };

  const handleMatching = async () => {
    if (!file) {
      setError("Please upload your resume first.");
      return;
    }

    if (!jobDescription.trim()) {
      setError("Please enter a job description.");
      return;
    }

    try {
      setError("");
      setLoading("matching");
      setActiveTab("matching");

      const result = await matchResume(file, jobDescription);
      setMatch(result);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Job matching failed. Check your backend terminal."
      );
    } finally {
      setLoading("");
    }
  };

  const resetResults = () => {
    setAnalysis(null);
    setMatch(null);
    setError("");
    setFile(null);
    setJobDescription("");
    setActiveTab("dashboard");
  };

  const getNumber = (value) => {
    if (typeof value === "number") return value;
    if (typeof value === "string") {
      const number = Number(value.replace("%", ""));
      return Number.isFinite(number) ? number : null;
    }
    return null;
  };

  const findValue = (object, keys) => {
    if (!object || typeof object !== "object") return null;

    for (const key of keys) {
      if (object[key] !== undefined && object[key] !== null) {
        return object[key];
      }
    }

    return null;
  };

  const matchScore = getNumber(
    findValue(match, ["hybrid_score", "match_score", "overall_score"])
  );

  const tfidfScore = getNumber(
    findValue(match, ["tfidf_score"])
  );

  const semanticScore = getNumber(
    findValue(match, ["semantic_score"])
  );

  const skillAnalysis = findValue(match, [
    "skill_analysis",
    "skills_analysis",
    "skill_gap",
  ]);

  const recommendations = findValue(match, [
    "recommendations",
    "skill_recommendations",
  ]);

  const skills = findValue(analysis, [
    "extracted_skills",
    "skills",
    "technical_skills",
  ]);

  const renderList = (items) => {
    if (!items) return <p className="muted">No data returned yet.</p>;

    if (!Array.isArray(items)) {
      return (
        <pre className="result-json">
          {JSON.stringify(items, null, 2)}
        </pre>
      );
    }

    if (items.length === 0) {
      return <p className="muted">No items found.</p>;
    }

    return (
      <div className="tag-list">
        {items.map((item, index) => (
          <span className="skill-tag" key={index}>
            {typeof item === "string"
              ? item
              : item.skill || item.name || JSON.stringify(item)}
          </span>
        ))}
      </div>
    );
  };

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Brain size={25} />
          </div>
          <div>
            <h2>SmartHire</h2>
            <span>AI RESUME ANALYZER</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <button
          className={`nav-item ${activeTab === "dashboard" ? "active" : ""}`}
          onClick={() => setActiveTab("dashboard")}
        >
          <LayoutDashboard size={19} />
          Dashboard
        </button>

        <button
          className={`nav-item ${activeTab === "analysis" ? "active" : ""}`}
          onClick={() => setActiveTab("analysis")}
        >
          <FileText size={19} />
          Resume Analysis
        </button>

        <button
          className={`nav-item ${activeTab === "matching" ? "active" : ""}`}
          onClick={() => setActiveTab("matching")}
        >
          <Target size={19} />
          Job Matching
        </button>

        <div className="sidebar-bottom">
          <Sparkles size={20} />
          <div>
            <strong>SmartHire AI</strong>
            <p>Build your career with AI</p>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <span className="breadcrumb">SmartHire / Workspace</span>
            <h1>
              {activeTab === "dashboard"
                ? "Dashboard"
                : activeTab === "analysis"
                ? "Resume Analysis"
                : "Job Matching"}
            </h1>
          </div>

          <div className="profile">
            <div className="profile-avatar">S</div>
            <span>Candidate</span>
          </div>
        </header>

        {error && (
          <div className="error-message">
            <AlertCircle size={19} />
            {error}
            <button onClick={() => setError("")}>×</button>
          </div>
        )}

        <section className="welcome-section">
          <div>
            <span className="eyebrow">AI-POWERED CAREER PLATFORM</span>
            <h2>Find your next career opportunity.</h2>
            <p>
              Analyze your resume, discover skill gaps and measure
              your compatibility with job opportunities.
            </p>
          </div>
          <div className="welcome-icon">
            <Brain size={58} />
          </div>
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-icon purple">
              <FileText />
            </div>
            <div>
              <span>Resume Status</span>
              <h3>{file ? "Uploaded" : "Not uploaded"}</h3>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon blue">
              <Brain />
            </div>
            <div>
              <span>Resume Analysis</span>
              <h3>{analysis ? "Completed" : "Pending"}</h3>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon green">
              <Target />
            </div>
            <div>
              <span>Job Match</span>
              <h3>
                {matchScore !== null ? `${matchScore}%` : "Not calculated"}
              </h3>
            </div>
          </div>
        </section>

        <section className="workspace-grid">
          <div className="panel upload-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">STEP 01</span>
                <h3>Upload your resume</h3>
              </div>
              <Upload size={22} />
            </div>

            <label className="upload-area">
              <input
                type="file"
                accept=".pdf,.docx"
                onChange={handleFileChange}
              />
              <div className="upload-icon">
                <Upload size={27} />
              </div>
              <strong>Click to upload your resume</strong>
              <span>PDF or DOCX · Maximum 5 MB</span>
            </label>

            {file && (
              <div className="file-selected">
                <FileText size={20} />
                <div>
                  <strong>{file.name}</strong>
                  <span>{(file.size / 1024).toFixed(1)} KB</span>
                </div>
                <button onClick={() => setFile(null)} title="Remove file">
                  <Trash2 size={18} />
                </button>
              </div>
            )}

            <button
              className="primary-button"
              onClick={handleAnalysis}
              disabled={!file || loading !== ""}
            >
              {loading === "analysis" ? (
                <LoaderCircle className="spin" size={19} />
              ) : (
                <Brain size={19} />
              )}
              Analyze Resume
            </button>
          </div>

          <div className="panel job-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">STEP 02</span>
                <h3>Target job description</h3>
              </div>
              <BriefcaseBusiness size={22} />
            </div>

            <textarea
              value={jobDescription}
              onChange={(event) => setJobDescription(event.target.value)}
              placeholder="Paste your target job description here...

Example:
Junior Python Developer
Required skills: Python, FastAPI, SQL..."
            />

            <div className="character-count">
              {jobDescription.length} characters
            </div>

            <button
              className="primary-button"
              onClick={handleMatching}
              disabled={!file || !jobDescription.trim() || loading !== ""}
            >
              {loading === "matching" ? (
                <LoaderCircle className="spin" size={19} />
              ) : (
                <Target size={19} />
              )}
              Analyze Job Match
            </button>
          </div>
        </section>

        {activeTab === "analysis" && (
          <section className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">RESUME REPORT</span>
                <h3>Resume analysis results</h3>
              </div>
              <CheckCircle className="success-icon" />
            </div>

            {!analysis && loading !== "analysis" ? (
              <p className="muted">Upload a resume and select Analyze Resume.</p>
            ) : analysis ? (
              <>
                <h4>Extracted Skills</h4>
                {renderList(skills)}
                <h4>Complete Analysis Response</h4>
                <pre className="result-json">
                  {JSON.stringify(analysis, null, 2)}
                </pre>
              </>
            ) : (
              <p className="muted">Analyzing your resume...</p>
            )}
          </section>
        )}

        {activeTab === "matching" && (
          <section className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">JOB COMPATIBILITY REPORT</span>
                <h3>Matching results</h3>
              </div>
              <Target className="success-icon" />
            </div>

            {!match && loading !== "matching" ? (
              <p className="muted">Enter a job description and select Analyze Job Match.</p>
            ) : match ? (
              <>
                <div className="score-grid">
                  <div className="score-card">
                    <span>Hybrid Score</span>
                    <strong>{matchScore !== null ? `${matchScore}%` : "—"}</strong>
                  </div>
                  <div className="score-card">
                    <span>TF-IDF Score</span>
                    <strong>{tfidfScore !== null ? `${tfidfScore}%` : "—"}</strong>
                  </div>
                  <div className="score-card">
                    <span>Semantic Score</span>
                    <strong>{semanticScore !== null ? `${semanticScore}%` : "—"}</strong>
                  </div>
                </div>

                <h4>Skill Analysis</h4>
                <pre className="result-json">
                  {JSON.stringify(skillAnalysis ?? "No separate skill analysis field returned.", null, 2)}
                </pre>

                <h4>Learning Recommendations</h4>
                {renderList(recommendations)}

                <h4>Complete Matching Response</h4>
                <pre className="result-json">
                  {JSON.stringify(match, null, 2)}
                </pre>
              </>
            ) : (
              <p className="muted">Matching your resume with the job...</p>
            )}
          </section>
        )}

        {activeTab === "dashboard" && (
          <section className="panel features-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">YOUR CAREER WORKSPACE</span>
                <h3>Smart analysis tools</h3>
              </div>
              <Sparkles size={22} />
            </div>

            <div className="feature-grid">
              <div className="feature-item">
                <Brain />
                <h4>NLP Resume Analysis</h4>
                <p>Extract technical skills and analyze resume content.</p>
              </div>

              <div className="feature-item">
                <Target />
                <h4>Hybrid Job Matching</h4>
                <p>Combine keyword and semantic similarity analysis.</p>
              </div>

              <div className="feature-item">
                <GraduationCap />
                <h4>Skill Gap Analysis</h4>
                <p>Identify missing skills and learning opportunities.</p>
              </div>
            </div>
          </section>
        )}

        <footer className="footer">
          SmartHire AI · AI-powered Resume Analyzer
          <button onClick={resetResults}>Reset workspace</button>
        </footer>
      </main>
    </div>
  );
}

export default App;
