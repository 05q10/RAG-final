"use client";

import { useState } from "react";
import { UploadForm } from "@/components/UploadForm";
import { TreeVisualizer } from "@/components/TreeVisualizer";
import { QueryPanel } from "@/components/QueryPanel";

export default function Home() {
  const [paperName, setPaperName] = useState<string | null>(null);
  const [treeData, setTreeData] = useState<any>(null);
  const [selectedNode, setSelectedNode] = useState<any>(null);
  
  // Tracing states
  const [exploredIds, setExploredIds] = useState<string[]>([]);
  const [backtrackedIds, setBacktrackedIds] = useState<string[]>([]);
  const [takenIds, setTakenIds] = useState<string[]>([]);
  const [finalId, setFinalId] = useState<string | null>(null);

  const fetchTree = async (name: string) => {
    try {
      const res = await fetch(`http://localhost:8001/papers/${encodeURIComponent(name)}/tree`);
      if (res.ok) {
        const data = await res.json();
        setTreeData(data);
        setPaperName(name);
      }
    } catch (e) {
      console.error("Failed to fetch tree", e);
    }
  };

  const handleQueryComplete = (result: any) => {
    if (!result) return;
    
    // Parse the trace and backtracking logs to determine coloring
    const explored = new Set<string>();
    const backtracked = new Set<string>();
    const taken = new Set<string>();

    if (result.trace) {
      result.trace.forEach((step: any) => {
        step.candidates?.forEach((c: any) => {
          if (c.node_id) explored.add(c.node_id);
        });
        if (step.selected_id) {
          taken.add(step.selected_id);
        }
      });
    }

    if (result.backtracking) {
      result.backtracking.forEach((bt: any) => {
        if (bt.node_id) {
          backtracked.add(bt.node_id);
          // If it was backtracked, it shouldn't be counted as the "final taken" anymore
          taken.delete(bt.node_id); 
        }
      });
    }

    setExploredIds(Array.from(explored));
    setBacktrackedIds(Array.from(backtracked));
    setTakenIds(Array.from(taken));
    setFinalId(result.node_id || null);
  };

  return (
    <main className="min-h-screen bg-slate-100 flex flex-col font-sans">
      <header className="bg-white border-b border-gray-200 px-6 py-4 flex items-center justify-between shadow-sm z-10">
        <h1 className="text-xl font-bold text-gray-800 tracking-tight">
          HiPath-RAG <span className="text-blue-500 font-normal">Explorer</span>
        </h1>
        {paperName && (
          <div className="text-sm font-medium text-gray-600 bg-gray-100 px-3 py-1 rounded-full">
            Paper: <span className="text-gray-900">{paperName}</span>
          </div>
        )}
      </header>

      <div className="flex-1 flex overflow-hidden">
        {!paperName ? (
          <div className="w-full flex items-center justify-center p-8 bg-[url('/grid.svg')] bg-center">
            <UploadForm onUploadSuccess={fetchTree} />
          </div>
        ) : (
          <>
            <div className="flex-1 flex flex-col relative h-full">
              <TreeVisualizer 
                treeData={treeData} 
                onNodeClick={setSelectedNode} 
                exploredIds={exploredIds}
                backtrackedIds={backtrackedIds}
                takenIds={takenIds}
                finalId={finalId}
                paperName={paperName}
              />
              
              {selectedNode && (
                <div className="absolute bottom-6 left-6 right-6 bg-white/90 backdrop-blur shadow-xl rounded-xl border border-gray-200 p-5 z-20 animate-in slide-in-from-bottom-4">
                  <div className="flex justify-between items-start mb-2">
                    <h3 className="font-semibold text-gray-800 text-lg">Node Data</h3>
                    <button onClick={() => setSelectedNode(null)} className="text-gray-400 hover:text-gray-700">✕</button>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <div className="text-xs font-semibold text-gray-500 uppercase">Text</div>
                      <div className="text-sm text-gray-700 mt-1 line-clamp-3">{selectedNode.text}</div>
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-gray-500 uppercase">Summary</div>
                      <div className="text-sm text-gray-700 mt-1 italic">{selectedNode.summary || "No summary"}</div>
                    </div>
                  </div>
                  <div className="mt-3 flex gap-3 text-xs text-gray-500">
                    <span className="bg-gray-100 px-2 py-1 rounded">Type: {selectedNode.type}</span>
                    <span className="bg-gray-100 px-2 py-1 rounded">Pages: {selectedNode.page_start} - {selectedNode.page_end}</span>
                  </div>
                </div>
              )}
            </div>

            <div className="w-96 shrink-0 h-full">
              <QueryPanel paperName={paperName} onQueryComplete={handleQueryComplete} />
            </div>
          </>
        )}
      </div>
    </main>
  );
}
