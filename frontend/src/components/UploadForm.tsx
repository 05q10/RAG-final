"use client";

import { useState } from "react";
import { UploadCloud, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

interface UploadFormProps {
  onUploadSuccess: (paperName: string) => void;
}

export function UploadForm({ onUploadSuccess }: UploadFormProps) {
  const [file, setFile] = useState<File | null>(null);
  const [loadPaperName, setLoadPaperName] = useState("");
  const [uploadPaperName, setUploadPaperName] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      setFile(selectedFile);
      if (!uploadPaperName) {
        setUploadPaperName(selectedFile.name.replace(/\.pdf$/i, ""));
      }
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || !uploadPaperName) return;

    // Optional: client-side file size check (~30 pages roughly 5MB as heuristic, though could be bypassed)
    if (file.size > 10 * 1024 * 1024) {
      setError("File exceeds 10MB limit. Please upload a smaller file.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`http://localhost:8001/papers/${encodeURIComponent(uploadPaperName)}/upload`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errorData = await res.json().catch(() => null);
        throw new Error(errorData?.detail || `Upload failed with status ${res.status}`);
      }

      const data = await res.json();
      
      // Poll for job completion
      const jobId = data.job_id;
      const poll = async () => {
        const pollRes = await fetch(`http://localhost:8001/jobs/${jobId}`);
        const pollData = await pollRes.json();
        if (pollData.status === "COMPLETED") {
          setLoading(false);
          onUploadSuccess(uploadPaperName);
        } else if (pollData.status === "FAILED") {
          setError(pollData.error || "Indexing failed");
          setLoading(false);
        } else {
          setTimeout(poll, 2000);
        }
      };
      
      poll();

    } catch (err: any) {
      setError(err.message || "An unexpected error occurred.");
      setLoading(false);
    }
  };

  const handleLoadExisting = (e: React.FormEvent) => {
    e.preventDefault();
    if (!loadPaperName) return;
    onUploadSuccess(loadPaperName);
  };

  return (
    <div className="flex flex-col items-center justify-center p-8 bg-white/50 backdrop-blur-xl rounded-2xl shadow-xl border border-gray-100 max-w-md w-full mx-auto animate-in fade-in zoom-in duration-500">
      <div className="w-16 h-16 bg-blue-50 text-blue-500 rounded-2xl flex items-center justify-center mb-6 shadow-sm">
        <UploadCloud size={32} />
      </div>
      <h2 className="text-2xl font-semibold text-gray-800 mb-2">Open Paper</h2>
      <p className="text-gray-500 text-center mb-8">
        Load an existing paper or upload a new PDF to index it into the tree.
      </p>

      <div className="w-full flex flex-col gap-4">
        <form onSubmit={handleLoadExisting} className="w-full flex flex-col gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Existing Paper Name</label>
            <input
              type="text"
              placeholder="e.g. ria"
              className="w-full px-4 py-2 border border-gray-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
              value={loadPaperName}
              onChange={(e) => setLoadPaperName(e.target.value)}
            />
          </div>

          <button
            type="submit"
            disabled={!loadPaperName}
            className="w-full py-3 px-4 bg-slate-800 hover:bg-slate-900 text-white font-medium rounded-lg shadow-md hover:shadow-lg transition-all disabled:opacity-70 flex items-center justify-center gap-2"
          >
            Load Existing Graph
          </button>
        </form>

        <div className="relative flex items-center py-2">
          <div className="flex-grow border-t border-gray-200"></div>
          <span className="flex-shrink-0 mx-4 text-gray-400 text-sm">Or upload new</span>
          <div className="flex-grow border-t border-gray-200"></div>
        </div>

        <form onSubmit={handleUpload} className="w-full flex flex-col gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">New PDF File</label>
            <input
              type="file"
              accept=".pdf"
              onChange={handleFileChange}
              className="w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 outline-none transition-all"
            />
          </div>

          {file && (
            <div className="animate-in fade-in slide-in-from-top-2 duration-300">
              <label className="block text-sm font-medium text-gray-700 mb-1">Save as (Name)</label>
              <input
                type="text"
                placeholder="Name for this paper"
                className="w-full px-4 py-2 border border-gray-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
                value={uploadPaperName}
                onChange={(e) => setUploadPaperName(e.target.value)}
                required
              />
            </div>
          )}

          {error && (
            <div className="p-3 bg-red-50 border border-red-100 text-red-600 text-sm rounded-lg">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading || !file || !uploadPaperName}
            className="w-full py-3 px-4 bg-blue-600 hover:bg-blue-700 text-white font-medium rounded-lg shadow-md hover:shadow-lg transition-all disabled:opacity-70 flex items-center justify-center gap-2"
          >
            {loading ? (
              <>
                <Loader2 className="animate-spin" size={20} />
                Indexing...
              </>
            ) : (
              "Upload & Index"
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
