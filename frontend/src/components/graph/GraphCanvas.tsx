import React, { useEffect, useRef, useCallback } from "react";
import cytoscape, { Core, EventObject } from "cytoscape";
import fcose from "cytoscape-fcose";
import { useGraphStore } from "@/store/graphStore";
import type { NodeType, EdgeType } from "@/api/types";

cytoscape.use(fcose);

/* ── node colour map ─────────────────────────────────────── */
const nodeColors: Record<NodeType, string> = {
  gene: "#0a0a0a",
  variant: "#404040",
  disease: "#525252",
  drug: "#737373",
  pathway: "#262626",
  clinical_trial: "#a3a3a3",
  publication: "#d4d4d4",
  phenotype: "#171717",
  biomarker: "#525252",
};

const nodeShapes: Record<NodeType, string> = {
  gene: "diamond",
  variant: "triangle",
  disease: "hexagon",
  drug: "round-rectangle",
  pathway: "octagon",
  clinical_trial: "star",
  publication: "rectangle",
  phenotype: "ellipse",
  biomarker: "barrel",
};

const edgeColors: Record<EdgeType, string> = {
  mutation_in: "#0a0a0a",
  targets: "#404040",
  treats: "#525252",
  associated_with: "#a3a3a3",
  analog_of: "#737373",
  participates_in: "#262626",
  published_in: "#d4d4d4",
  has_phenotype: "#171717",
  biomarker_for: "#525252",
  similar_to: "#737373",
};

/* ── stylesheet ──────────────────────────────────────────── */
const baseStylesheet: cytoscape.Stylesheet[] = [
  {
    selector: "node",
    style: {
      label: "data(label)",
      "font-size": "10px",
      color: "#171717",
      "text-valign": "bottom",
      "text-margin-y": 6,
      "background-color": "#737373",
      width: 30,
      height: 30,
      "border-width": 2,
      "border-color": "#a3a3a3",
      "text-outline-width": 1,
      "text-outline-color": "#ffffff",
    },
  },
  {
    selector: "edge",
    style: {
      width: 1.5,
      "line-color": "#a3a3a3",
      "target-arrow-color": "#a3a3a3",
      "target-arrow-shape": "triangle",
      "curve-style": "bezier",
      opacity: 0.6,
      label: "data(type)",
      "font-size": "7px",
      color: "#737373",
      "text-rotation": "autorotate",
      "text-outline-width": 1,
      "text-outline-color": "#ffffff",
    },
  },
  {
    selector: "node:selected",
    style: {
      "border-width": 3,
      "border-color": "#0a0a0a",
      "background-color": "#262626",
    },
  },
  {
    selector: "node.hover",
    style: {
      "border-color": "#0a0a0a",
      "border-width": 3,
    },
  },
  {
    selector: "edge:selected",
    style: {
      width: 3,
      "line-color": "#0a0a0a",
      opacity: 1,
    },
  },
];

/* ── component ───────────────────────────────────────────── */

interface GraphCanvasProps {
  className?: string;
}

export default function GraphCanvas({ className = "" }: GraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);

  const {
    filteredNodes,
    filteredEdges,
    layout,
    selectNode,
    selectEdge,
    setHoveredNode,
    fitView,
    setViewport,
  } = useGraphStore();

  const nodes = filteredNodes();
  const edges = filteredEdges();

  /* ── initialise Cytoscape ──────────────────────────── */
  useEffect(() => {
    if (!containerRef.current) return;

    const cy = cytoscape({
      container: containerRef.current,
      style: baseStylesheet,
      minZoom: 0.1,
      maxZoom: 5,
      wheelSensitivity: 0.3,
    });

    cyRef.current = cy;

    /* events */
    cy.on("tap", "node", (evt: EventObject) => {
      selectNode(evt.target.id());
    });

    cy.on("tap", "edge", (evt: EventObject) => {
      selectEdge(evt.target.id());
    });

    cy.on("tap", (evt: EventObject) => {
      if (evt.target === cy) {
        selectNode(null);
        selectEdge(null);
      }
    });

    cy.on("mouseover", "node", (evt: EventObject) => {
      evt.target.addClass("hover");
      setHoveredNode(evt.target.id());
    });

    cy.on("mouseout", "node", (evt: EventObject) => {
      evt.target.removeClass("hover");
      setHoveredNode(null);
    });

    cy.on("viewport", () => {
      setViewport({ zoom: cy.zoom(), pan: cy.pan() });
    });

    return () => {
      cy.destroy();
      cyRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ── sync data to Cytoscape ────────────────────────── */
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;

    cy.batch(() => {
      cy.elements().remove();

      const cyNodes = nodes.map((n) => ({
        data: { id: n.id, label: n.label, type: n.type, ...n.properties },
        style: {
          "background-color": nodeColors[n.type] ?? "#475569",
          shape: nodeShapes[n.type] ?? "ellipse",
          width: 24 + (n.degree ?? 0) * 2,
          height: 24 + (n.degree ?? 0) * 2,
        },
      }));

      const cyEdges = edges.map((e) => ({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          type: e.type,
          weight: e.weight ?? 1,
        },
        style: {
          "line-color": edgeColors[e.type] ?? "#475569",
          "target-arrow-color": edgeColors[e.type] ?? "#475569",
          width: 1 + (e.weight ?? 1) * 0.5,
        },
      }));

      cy.add([...cyNodes, ...cyEdges]);
    });

    /* run layout */
    const layoutRun = cy.layout({
      name: layout.name as string,
      animate: layout.animate,
      nodeSeparation: layout.nodeSeparation,
      idealEdgeLength: layout.idealEdgeLength,
      randomize: false,
    } as cytoscape.LayoutOptions);

    layoutRun.run();
  }, [nodes, edges, layout]);

  /* ── fit view trigger ──────────────────────────────── */
  useEffect(() => {
    if (fitView && cyRef.current) {
      cyRef.current.fit(undefined, 40);
    }
  }, [fitView]);

  return (
    <div ref={containerRef} className={`graph-canvas bg-white ${className}`} />
  );
}
