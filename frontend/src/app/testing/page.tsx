"use client";

import { useState, useEffect } from "react";
import { TreeVisualizer } from "@/components/TreeVisualizer";
import { Loader2 } from "lucide-react";

export default function TestingPage() {
  // Upload State
  const [file, setFile] = useState<File | null>(null);
  const [uploadName, setUploadName] = useState("");
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState("");

  // App State
  const [paperName, setPaperName] = useState<string | null>(null);
  const [treeData, setTreeData] = useState<any>(null);

  // Questions State
  const [genN, setGenN] = useState(15);
  const [generating, setGenerating] = useState(false);
  const [draftQuestions, setDraftQuestions] = useState<any[]>([]);

  // Benchmark State
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<any>(null);

  // History State
  const [historyRuns, setHistoryRuns] = useState<any[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [activeTrace, setActiveTrace] = useState<any>(null);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || !uploadName) return;

    setUploading(true);
    setStatus("Uploading...");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`http://localhost:8001/testing/upload?paper_name=${encodeURIComponent(uploadName)}`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) throw new Error("Upload failed");

      const data = await res.json();
      const jobId = data.job_id;

      const poll = async () => {
        setStatus("Indexing... (this may take a few minutes)");
        const pollRes = await fetch(`http://localhost:8001/jobs/${jobId}`);
        const pollData = await pollRes.json();
        if (pollData.status === "COMPLETED") {
          setStatus("Complete!");
          setUploading(false);
          setPaperName(uploadName);
          fetchHistory(uploadName);
        } else if (pollData.status === "FAILED") {
          setStatus("Failed: " + pollData.error);
          setUploading(false);
        } else {
          setTimeout(poll, 2000);
        }
      };
      poll();
    } catch (err: any) {
      setStatus("Error: " + err.message);
      setUploading(false);
    }
  };

  const fetchHistory = async (name: string) => {
    try {
      const res = await fetch(`http://localhost:8001/testing/runs/${encodeURIComponent(name)}`);
      if (res.ok) {
        const data = await res.json();
        setHistoryRuns(data);
      }
    } catch (e) { }
  };

  const generateQuestions = async () => {
    if (!paperName) return;
    setGenerating(true);
    try {
      const res = await fetch(`http://localhost:8001/testing/generate-questions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_name: paperName, n: genN })
      });
      const data = await res.json();
      setDraftQuestions(data);
    } catch (e) {
      alert("Failed to generate questions");
    }
    setGenerating(false);
  };

  const saveQuestions = async () => {
    if (!paperName || !draftQuestions.length) return;
    try {
      const res = await fetch(`http://localhost:8001/testing/save-questions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_name: paperName, questions: draftQuestions })
      });
      if (res.ok) {
        alert("Saved successfully!");
      }
    } catch (e) {
      alert("Failed to save");
    }
  };

  const runBenchmark = async () => {
    if (!paperName) return;
    setRunning(true);
    setResults(null);
    try {
      const res = await fetch(`http://localhost:8001/testing/run-benchmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_name: paperName })
      });
      if (res.ok) {
        const data = await res.json();
        setResults(data);
        fetchHistory(paperName);
      } else {
        alert("Failed to run benchmark");
      }
    } catch (e) {
      alert("Failed to run benchmark");
    }
    setRunning(false);
  };

  const fetchTrace = async (runId: string, qId: string) => {
    try {
      const res = await fetch(`http://localhost:8001/testing/runs/${runId}/${qId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveTrace(data);
      }
    } catch (e) {
      alert("Failed to fetch trace");
    }
  };

  const updateDraft = (idx: number, field: string, value: string) => {
    const newDrafts = [...draftQuestions];
    if (field === "expected_node_ids") {
      newDrafts[idx][field] = value.split(",").map(v => v.trim()).filter(Boolean);
    } else {
      newDrafts[idx][field] = value;
    }
    setDraftQuestions(newDrafts);
  };

  return (
    <div className="min-h-screen p-8 bg-slate-50 text-slate-800">
      <h1 className="text-2xl font-bold mb-6">Testing & Benchmarking</h1>

      {!paperName ? (
        <div className="max-w-md bg-white p-6 rounded shadow border border-slate-200">
          <h2 className="text-lg font-semibold mb-4">Upload Paper for Testing</h2>
          <form onSubmit={handleUpload} className="space-y-4">
            <div>
              <label className="block text-sm font-medium mb-1">PDF File</label>
              <input type="file" accept=".pdf" onChange={e => {
                const f = e.target.files?.[0];
                if (f) {
                  setFile(f);
                  if (!uploadName) setUploadName(f.name.replace(/\.pdf$/i, ""));
                }
              }} />
            </div>
            <div>
              <label className="block text-sm font-medium mb-1">Paper Name</label>
              <input type="text" value={uploadName} onChange={e => setUploadName(e.target.value)} className="w-full border p-2 rounded" required />
            </div>
            <button type="submit" disabled={uploading || !file || !uploadName} className="bg-blue-600 text-white px-4 py-2 rounded flex gap-2 disabled:opacity-50">
              {uploading && <Loader2 className="animate-spin" size={20} />} Upload & Index
            </button>
            <div className="text-sm text-gray-500">{status}</div>
          </form>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-8">

          {/* Left Column: Questions & Tree */}
          <div className="space-y-8 flex flex-col">
            
            <div className="bg-white p-4 rounded shadow border border-slate-200 overflow-hidden order-1">
              <h2 className="text-lg font-semibold mb-4 flex items-center justify-between">
                Draft Questions
                <div className="flex gap-2 items-center">
                  <input type="number" value={genN} onChange={e => setGenN(parseInt(e.target.value))} className="border p-1 w-16 text-sm rounded" />
                  <button onClick={generateQuestions} disabled={generating} className="bg-blue-600 text-white px-3 py-1 text-sm rounded flex gap-2 items-center disabled:opacity-50">
                    {generating && <Loader2 className="animate-spin" size={14} />} Generate
                  </button>
                  <button onClick={saveQuestions} className="bg-green-600 text-white px-3 py-1 text-sm rounded">Save</button>
                </div>
              </h2>

              <div className="max-h-[350px] overflow-auto border border-gray-200 rounded">
                <table className="w-full text-sm text-left">
                  <thead className="bg-gray-100 sticky top-0">
                    <tr>
                      <th className="p-2 w-1/3">Question</th>
                      <th className="p-2 w-1/3">Expected Answer</th>
                      <th className="p-2">Expected Node IDs</th>
                      <th className="p-2 w-16">Cat</th>
                      <th className="p-2 w-8"></th>
                    </tr>
                  </thead>
                  <tbody>
                    {draftQuestions.map((q, i) => (
                      <tr key={i} className="border-b">
                        <td className="p-2">
                          <textarea className="w-full border p-1" rows={3} value={q.question} onChange={e => updateDraft(i, "question", e.target.value)} />
                        </td>
                        <td className="p-2">
                          <textarea className="w-full border p-1" rows={3} value={q.expected_answer} onChange={e => updateDraft(i, "expected_answer", e.target.value)} />
                        </td>
                        <td className="p-2">
                          <textarea className="w-full border p-1" rows={3} value={(q.expected_node_ids || []).join(",\n")} onChange={e => updateDraft(i, "expected_node_ids", e.target.value)} />
                        </td>
                        <td className="p-2">
                          <input type="text" className="w-full border p-1" value={q.category} onChange={e => updateDraft(i, "category", e.target.value)} />
                        </td>
                        <td className="p-2 text-red-500 cursor-pointer" onClick={() => setDraftQuestions(draftQuestions.filter((_, idx) => idx !== i))}>✕</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-white p-4 rounded shadow border border-slate-200 order-2">
              <h2 className="text-lg font-semibold mb-4">Paper: {paperName}</h2>
              <div className="h-[400px]">
                <TreeVisualizer paperName={paperName} treeData={null} onNodeClick={() => { }} />
              </div>
            </div>
          </div>


          {/* Right Column: Benchmark Runs & History */}
          <div className="space-y-8">
            <div className="bg-white p-4 rounded shadow border border-slate-200">
              <div className="flex justify-between items-center mb-4">
                <h2 className="text-lg font-semibold">Benchmark Runs</h2>
                <button onClick={runBenchmark} disabled={running} className="bg-indigo-600 text-white px-4 py-2 rounded text-sm flex gap-2 items-center disabled:opacity-50">
                  {running && <Loader2 className="animate-spin" size={16} />} Run Benchmark
                </button>
              </div>

              {historyRuns.length > 0 && (
                <div className="mb-4">
                  <label className="text-sm font-medium mr-2">History:</label>
                  <select className="border p-1 rounded text-sm" value={selectedRunId} onChange={e => {
                    setSelectedRunId(e.target.value);
                    const run = historyRuns.find(r => r.run_id === e.target.value);
                    if (run) {
                      // Fetch actual results json to show if needed, for now just shows summary
                    }
                  }}>
                    <option value="">-- Select past run --</option>
                    {historyRuns.map(r => (
                      <option key={r.run_id} value={r.run_id}>{r.run_id} (Score: {r.summary?.answer_correctness})</option>
                    ))}
                  </select>
                </div>
              )}

              {results && (
                <div>
                  <div className="bg-slate-100 p-4 rounded mb-4 grid grid-cols-4 gap-4 text-sm font-medium">
                    <div>Questions: {results.summary.num_questions}</div>
                    <div>Success Rate: {results.summary.success_rate}</div>
                    <div>Avg Overlap: {results.summary.avg_node_overlap}</div>
                    <div>Correctness: {results.summary.answer_correctness}</div>
                  </div>

                  <div className="max-h-[500px] overflow-auto border border-gray-200 rounded">
                    <table className="w-full text-sm text-left whitespace-nowrap">
                      <thead className="bg-gray-100">
                        <tr>
                          <th className="p-2">Q ID</th>
                          <th className="p-2">Success</th>
                          <th className="p-2">Overlap</th>
                          <th className="p-2">Verdict</th>
                          <th className="p-2">Steps</th>
                          <th className="p-2">Trace</th>
                        </tr>
                      </thead>
                      <tbody>
                        {results.results.map((r: any, i: number) => (
                          <tr key={i} className="border-b hover:bg-slate-50">
                            <td className="p-2" title={r.question}>{r.id}</td>
                            <td className="p-2">{r.success ? "✅" : "❌"}</td>
                            <td className="p-2">{r.node_overlap?.toFixed(2)}</td>
                            <td className="p-2 font-bold" style={{ color: r.verdict === 'correct' ? 'green' : r.verdict === 'partial' ? 'orange' : 'red' }}>{r.verdict}</td>
                            <td className="p-2">{r.num_steps}</td>
                            <td className="p-2 text-blue-500 cursor-pointer" onClick={() => fetchTrace(results.run_id, r.id)}>View</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>

            {activeTrace && (
              <div className="bg-slate-900 text-green-400 p-4 rounded shadow overflow-auto max-h-[600px] text-xs font-mono">
                <div className="flex justify-between items-center text-white mb-2">
                  <span className="font-bold">Raw Trace Log</span>
                  <button onClick={() => setActiveTrace(null)}>✕</button>
                </div>
                <pre>{JSON.stringify(activeTrace, null, 2)}</pre>
              </div>
            )}
          </div>

        </div>
      )}
    </div>
  );
}
