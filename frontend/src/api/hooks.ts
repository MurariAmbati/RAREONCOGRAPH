import {
  useQuery,
  useMutation,
  useInfiniteQuery,
  UseQueryOptions,
  UseInfiniteQueryOptions,
} from "@tanstack/react-query";
import { get, post } from "./client";
import type {
  Case,
  CaseCreatePayload,
  CaseListItem,
  TransferResult,
  Evidence,
  EvidenceSearchParams,
  GraphData,
  GraphQuery,
  DiseasePack,
  Publication,
  LiteratureSearchParams,
  OntologyTerm,
  BenchmarkRun,
  BenchmarkComparison,
  PaginatedResponse,
  SystemHealth,
  SearchSuggestion,
} from "./types";

/* ── query key factories ─────────────────────────────────── */

export const queryKeys = {
  cases: {
    all: ["cases"] as const,
    list: (params?: Record<string, unknown>) => ["cases", "list", params] as const,
    detail: (id: string) => ["cases", id] as const,
  },
  transfer: {
    result: (caseId: string) => ["transfer", caseId] as const,
  },
  evidence: {
    search: (params: EvidenceSearchParams) => ["evidence", params] as const,
    byCase: (caseId: string) => ["evidence", "case", caseId] as const,
  },
  graph: {
    data: (query: GraphQuery) => ["graph", query] as const,
    neighborhood: (nodeId: string, depth: number) =>
      ["graph", "neighborhood", nodeId, depth] as const,
  },
  diseasePacks: {
    all: ["diseasePacks"] as const,
    detail: (id: string) => ["diseasePacks", id] as const,
  },
  literature: {
    search: (params: LiteratureSearchParams) => ["literature", params] as const,
  },
  ontology: {
    search: (query: string, source?: string) => ["ontology", query, source] as const,
  },
  benchmarks: {
    runs: ["benchmarks", "runs"] as const,
    comparison: (metric: string) => ["benchmarks", "comparison", metric] as const,
  },
  system: {
    health: ["system", "health"] as const,
  },
  suggestions: {
    search: (query: string) => ["suggestions", query] as const,
  },
} as const;

/* ── Case hooks ──────────────────────────────────────────── */

export function useCases(
  params?: Record<string, unknown>,
  options?: Partial<UseQueryOptions<PaginatedResponse<CaseListItem>>>,
) {
  return useQuery({
    queryKey: queryKeys.cases.list(params),
    queryFn: () => get<PaginatedResponse<CaseListItem>>("/cases", params),
    staleTime: 30_000,
    ...options,
  });
}

export function useCase(
  id: string,
  options?: Partial<UseQueryOptions<Case>>,
) {
  return useQuery({
    queryKey: queryKeys.cases.detail(id),
    queryFn: () => get<Case>(`/cases/${encodeURIComponent(id)}`),
    enabled: !!id,
    staleTime: 60_000,
    ...options,
  });
}

export function useCreateCase() {
  return useMutation({
    mutationFn: (payload: CaseCreatePayload) =>
      post<Case>("/cases", payload),
  });
}

/* ── Transfer / analog hooks ─────────────────────────────── */

export function useTransferAnalysis(
  caseId: string,
  options?: Partial<UseQueryOptions<TransferResult>>,
) {
  return useQuery({
    queryKey: queryKeys.transfer.result(caseId),
    queryFn: () => get<TransferResult>(`/cases/${encodeURIComponent(caseId)}/transfer`),
    enabled: !!caseId,
    staleTime: 5 * 60_000,
    ...options,
  });
}

export function useRunTransferAnalysis() {
  return useMutation({
    mutationFn: (caseId: string) =>
      post<TransferResult>(`/cases/${encodeURIComponent(caseId)}/transfer/run`),
  });
}

/* ── Evidence hooks ──────────────────────────────────────── */

export function useEvidence(
  params: EvidenceSearchParams,
  options?: Partial<UseQueryOptions<PaginatedResponse<Evidence>>>,
) {
  return useQuery({
    queryKey: queryKeys.evidence.search(params),
    queryFn: () =>
      get<PaginatedResponse<Evidence>>("/evidence", params as Record<string, unknown>),
    staleTime: 60_000,
    ...options,
  });
}

export function useCaseEvidence(
  caseId: string,
  options?: Partial<UseQueryOptions<Evidence[]>>,
) {
  return useQuery({
    queryKey: queryKeys.evidence.byCase(caseId),
    queryFn: () => get<Evidence[]>(`/cases/${encodeURIComponent(caseId)}/evidence`),
    enabled: !!caseId,
    ...options,
  });
}

/* ── Graph hooks ─────────────────────────────────────────── */

export function useGraphData(
  query: GraphQuery,
  options?: Partial<UseQueryOptions<GraphData>>,
) {
  return useQuery({
    queryKey: queryKeys.graph.data(query),
    queryFn: () =>
      post<GraphData>("/graph/query", query),
    staleTime: 2 * 60_000,
    ...options,
  });
}

export function useGraphNeighborhood(
  nodeId: string,
  depth: number = 1,
  options?: Partial<UseQueryOptions<GraphData>>,
) {
  return useQuery({
    queryKey: queryKeys.graph.neighborhood(nodeId, depth),
    queryFn: () =>
      get<GraphData>(`/graph/neighborhood/${encodeURIComponent(nodeId)}`, { depth }),
    enabled: !!nodeId,
    ...options,
  });
}

/* ── Disease pack hooks ──────────────────────────────────── */

export function useDiseasePackages(
  options?: Partial<UseQueryOptions<DiseasePack[]>>,
) {
  return useQuery({
    queryKey: queryKeys.diseasePacks.all,
    queryFn: () => get<DiseasePack[]>("/disease-packs"),
    staleTime: 10 * 60_000,
    ...options,
  });
}

export function useDiseasePack(
  id: string,
  options?: Partial<UseQueryOptions<DiseasePack>>,
) {
  return useQuery({
    queryKey: queryKeys.diseasePacks.detail(id),
    queryFn: () => get<DiseasePack>(`/disease-packs/${encodeURIComponent(id)}`),
    enabled: !!id,
    staleTime: 10 * 60_000,
    ...options,
  });
}

/* ── Literature hooks ────────────────────────────────────── */

export function useLiteratureSearch(
  params: LiteratureSearchParams,
  options?: Partial<
    UseInfiniteQueryOptions<PaginatedResponse<Publication>, Error, PaginatedResponse<Publication>, PaginatedResponse<Publication>, readonly unknown[]>
  >,
) {
  return useInfiniteQuery({
    queryKey: [...queryKeys.literature.search(params)] as const,
    queryFn: ({ pageParam }) =>
      get<PaginatedResponse<Publication>>("/literature/search", {
        ...params,
        page: pageParam as number,
      } as Record<string, unknown>),
    initialPageParam: 1 as number,
    getNextPageParam: (lastPage) =>
      lastPage.page < lastPage.pages ? lastPage.page + 1 : undefined,
    enabled: !!params.query,
    staleTime: 5 * 60_000,
    ...options,
  });
}

/* ── Ontology hooks ──────────────────────────────────────── */

export function useOntologySearch(
  query: string,
  source?: string,
  options?: Partial<UseQueryOptions<OntologyTerm[]>>,
) {
  return useQuery({
    queryKey: queryKeys.ontology.search(query, source),
    queryFn: () =>
      get<OntologyTerm[]>("/ontology/search", { q: query, source }),
    enabled: query.length >= 2,
    staleTime: 5 * 60_000,
    ...options,
  });
}

/* ── Benchmark hooks ─────────────────────────────────────── */

export function useBenchmarkRuns(
  options?: Partial<UseQueryOptions<BenchmarkRun[]>>,
) {
  return useQuery({
    queryKey: queryKeys.benchmarks.runs,
    queryFn: () => get<BenchmarkRun[]>("/benchmarks/runs"),
    staleTime: 5 * 60_000,
    ...options,
  });
}

export function useBenchmarkComparison(
  metric: string,
  options?: Partial<UseQueryOptions<BenchmarkComparison>>,
) {
  return useQuery({
    queryKey: queryKeys.benchmarks.comparison(metric),
    queryFn: () =>
      get<BenchmarkComparison>(`/benchmarks/compare`, { metric }),
    enabled: !!metric,
    staleTime: 5 * 60_000,
    ...options,
  });
}

/* ── System hooks ────────────────────────────────────────── */

export function useSystemHealth(
  options?: Partial<UseQueryOptions<SystemHealth>>,
) {
  return useQuery({
    queryKey: queryKeys.system.health,
    queryFn: () => get<SystemHealth>("/system/health"),
    refetchInterval: 60_000,
    ...options,
  });
}

/* ── Autocomplete hook ───────────────────────────────────── */

export function useSearchSuggestions(
  query: string,
  options?: Partial<UseQueryOptions<SearchSuggestion[]>>,
) {
  return useQuery({
    queryKey: queryKeys.suggestions.search(query),
    queryFn: () =>
      get<SearchSuggestion[]>("/search/suggestions", { q: query }),
    enabled: query.length >= 2,
    staleTime: 30_000,
    ...options,
  });
}
