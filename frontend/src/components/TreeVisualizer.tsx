"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { ReactFlow, Controls, Background, Node, Edge, useNodesState, useEdgesState, Position, Handle } from "@xyflow/react";
import dagre from "dagre";
import { cn } from "@/lib/utils";

interface TreeVisualizerProps {
  treeData: any;
  onNodeClick: (node: any) => void;
  exploredIds?: string[];
  backtrackedIds?: string[];
  takenIds?: string[];
  finalId?: string | null;
  paperName?: string | null;
}

const nodeWidth = 200;
const nodeHeight = 60;



const CustomNode = ({ data }: any) => {
  if (!data) return null;
  return (
    <>
      <Handle type="target" position={Position.Top} className="opacity-0" />
      <div className={cn(
        "px-3 py-2 shadow-sm rounded-md border-2 bg-white flex flex-col text-xs transition-colors",
        data.type === "heading" ? "border-indigo-200 border-l-4 border-l-indigo-500" : "border-slate-200 border-l-4 border-l-slate-400",
        data.isFinal ? "border-green-500 shadow-green-100 ring-4 ring-green-100" :
          data.isTaken ? "border-green-400" :
            data.isBacktracked ? "border-amber-400" :
              data.isExplored ? "border-blue-400" :
                ""
      )}>
        <span className="font-semibold text-slate-800 truncate mb-1" title={data.text || ""}>{data.text || "(empty)"}</span>
        <span className="text-slate-500 flex justify-between">
          <span className="capitalize">{data.type || "unknown"}</span>
          {data.pageStart !== null && data.pageStart !== undefined && <span>pg {data.pageStart}</span>}
        </span>
      </div>
      <Handle type="source" position={Position.Bottom} className="opacity-0" />
    </>
  );
};

const nodeTypes = { custom: CustomNode };

export function TreeVisualizer({ paperName }: TreeVisualizerProps) {
  if (!paperName) {
    return (
      <div className="flex-1 w-full bg-slate-50 rounded-xl overflow-hidden border border-slate-200 shadow-inner relative min-h-[600px] flex items-center justify-center text-gray-500">
        Loading tree...
      </div>
    );
  }

  return (
    <div className="flex-1 w-full bg-white rounded-xl overflow-hidden border border-slate-200 shadow-inner relative min-h-[600px]">
      <iframe
        src={`http://localhost:8001/tree_views/${paperName}.html`}
        className="absolute inset-0 w-full h-full border-0"
        title="Document Tree"
      />
    </div>
  );
}
