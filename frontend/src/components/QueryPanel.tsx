"use client";

import { useState } from "react";
import { Send, Loader2, CheckCircle, AlertTriangle, XCircle, Search } from "lucide-react";

interface QueryPanelProps {
  paperName: string;
  onQueryComplete: (result: any) => void;
}

export function QueryPanel({ paperName, onQueryComplete }: QueryPanelProps) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<any>(null);

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`http://localhost:8001/papers/${encodeURIComponent(paperName)}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      if (!res.ok) {
        throw new Error("Failed to start query");
      }

      const data = await res.json();
      const jobId = data.job_id;

      const poll = async () => {
        const pollRes = await fetch(`http://localhost:8001/jobs/${jobId}`);
        const pollData = await pollRes.json();

        if (pollData.status === "COMPLETED") {
          setLoading(false);
          setResult(pollData.result);
          onQueryComplete(pollData.result);
        } else if (pollData.status === "FAILED") {
          setError(pollData.error || "Query failed");
          setLoading(false);
        } else {
          setTimeout(poll, 2000);
        }
      };

      poll();

    } catch (err: any) {
      setError(err.message || "An error occurred");
      setLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-full bg-white border-l border-gray-200 shadow-xl overflow-hidden">
      <div className="p-4 border-b border-gray-100 bg-gray-50/50">
        <form onSubmit={handleQuery} className="flex gap-2 relative">
          <input
            type="text"
            placeholder="Ask a question about this paper..."
            className="flex-1 px-4 py-2.5 pr-10 border border-gray-200 rounded-lg text-gray-900 focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none text-sm transition-all shadow-sm"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="submit"
            disabled={loading || !query}
            className="absolute right-1 top-1 p-1.5 text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-all"
          >
            {loading ? <Loader2 size={18} className="animate-spin" /> : <Send size={18} />}
          </button>
        </form>
      </div>

      <div className="flex-1 overflow-y-auto p-4 flex flex-col gap-4 bg-slate-50/30">
        {error && (
          <div className="p-3 bg-red-50 text-red-700 text-sm rounded-lg border border-red-100 flex items-start gap-2">
            <XCircle size={16} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {loading && (
          <div className="flex flex-col items-center justify-center h-40 text-gray-500 gap-3">
            <Search className="animate-bounce text-blue-400" size={32} />
            <p className="text-sm font-medium">Navigating document tree...</p>
          </div>
        )}

        {result && (
          <div className="animate-in fade-in slide-in-from-bottom-2 flex flex-col gap-6">
            
            <div className={`p-5 rounded-xl border shadow-sm ${result.success ? "bg-green-50/50 border-green-200" : "bg-red-50/50 border-red-200"}`}>
              <h3 className="font-semibold text-gray-800 mb-2 flex items-center gap-2">
                {result.success ? <CheckCircle className="text-green-500" size={20} /> : <XCircle className="text-red-500" size={20} />}
                Final Answer
              </h3>
              <p className="text-sm text-gray-700 whitespace-pre-wrap leading-relaxed">{result.answer || result.reason}</p>
              
              {result.limitations && (
                <div className="mt-4 pt-3 border-t border-gray-200/50 text-xs text-gray-600">
                  <span className="font-semibold text-amber-600 flex items-center gap-1 mb-1">
                    <AlertTriangle size={14} /> Limitations
                  </span>
                  {result.limitations}
                </div>
              )}
              
              <div className="mt-4 flex gap-4 text-xs font-medium text-gray-500">
                <span className="bg-white px-2 py-1 rounded-md shadow-sm border border-gray-100">Conf: {Math.round(result.confidence * 100)}%</span>
                <span className="bg-white px-2 py-1 rounded-md shadow-sm border border-gray-100">Attempts: {result.attempts}</span>
                {result.page_start && <span className="bg-white px-2 py-1 rounded-md shadow-sm border border-gray-100">Pages: {result.page_start}-{result.page_end}</span>}
              </div>
            </div>

            <div className="flex flex-col gap-3">
              <h4 className="font-semibold text-sm text-gray-700 uppercase tracking-wider pl-1">Traversal Trace</h4>
              <div className="flex flex-col gap-2 relative before:absolute before:inset-y-2 before:left-3 before:w-px before:bg-gray-200">
                
                {result.trace?.map((step: any, i: number) => (
                  <div key={i} className="relative pl-8">
                    <div className="absolute left-2 top-2 w-2 h-2 rounded-full bg-blue-500 ring-4 ring-white" />
                    <div className="bg-white p-3 rounded-lg border border-gray-100 shadow-sm text-sm">
                      <div className="font-medium text-gray-800 mb-1">Step {step.step}: Evaluated {step.candidates.length} candidates</div>
                      {step.current_node && <div className="text-xs text-gray-500 mb-2">From: {step.current_node}</div>}
                      
                      <div className="flex flex-col gap-1 mt-2">
                        {step.candidates.map((c: any, j: number) => (
                          <div key={j} className={`text-xs px-2 py-1.5 rounded-md flex justify-between ${c.node_id === step.selected_id ? 'bg-blue-50 text-blue-700 border border-blue-100 font-medium' : 'bg-gray-50 text-gray-600'}`}>
                            <span className="truncate pr-2">{c.heading}</span>
                            <span>{c.score.toFixed(2)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                ))}

                {result.backtracking?.map((bt: any, i: number) => (
                  <div key={`bt-${i}`} className="relative pl-8">
                    <div className="absolute left-2 top-2 w-2 h-2 rounded-full bg-amber-500 ring-4 ring-white" />
                    <div className="bg-amber-50/50 p-3 rounded-lg border border-amber-200 text-sm">
                      <div className="font-medium text-amber-800 flex items-center gap-2 mb-1">
                        Attempt {bt.attempt} Rejected
                      </div>
                      <div className="text-xs text-amber-700/80 mb-2">Pages {bt.page_start}-{bt.page_end}</div>
                      <div className="text-xs text-gray-600 bg-white/60 p-2 rounded-md">
                        {bt.verification.limitations || "Not enough context."}
                      </div>
                    </div>
                  </div>
                ))}
                
                {result.success && (
                  <div className="relative pl-8">
                    <div className="absolute left-1.5 top-2 w-3 h-3 rounded-full bg-green-500 ring-4 ring-white" />
                    <div className="bg-green-50 text-green-800 p-3 rounded-lg border border-green-200 text-sm font-medium">
                      Final Answer Verified
                    </div>
                  </div>
                )}
                
              </div>
            </div>

          </div>
        )}
      </div>
    </div>
  );
}
