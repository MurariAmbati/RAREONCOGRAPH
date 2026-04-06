import React, { useMemo, useState, useCallback } from "react";
import {
  ChevronUp,
  ChevronDown,
  ChevronsLeft,
  ChevronsRight,
  ChevronLeft,
  ChevronRight,
  Search,
} from "lucide-react";

/* ── types ───────────────────────────────────────────────── */

export interface Column<T> {
  key: string;
  header: string;
  accessor?: (row: T) => React.ReactNode;
  render?: (row: T) => React.ReactNode;
  sortable?: boolean;
  sortValue?: (row: T) => string | number;
  filterable?: boolean;
  width?: string;
}

interface DataTableProps<T> {
  columns: Column<T>[];
  data: T[];
  pageSize?: number;
  keyExtractor?: (row: T) => string;
  onRowClick?: (row: T) => void;
  emptyMessage?: string;
  className?: string;
  searchable?: boolean;
  stickyHeader?: boolean;
}

type SortDir = "asc" | "desc" | null;

/* ── component ───────────────────────────────────────────── */

export default function DataTable<T>({
  columns,
  data,
  pageSize = 20,
  keyExtractor: keyExtractorProp,
  onRowClick,
  emptyMessage = "No data available.",
  className = "",
  searchable = true,
  stickyHeader = true,
}: DataTableProps<T>) {
  const keyExtractor = keyExtractorProp ?? ((row: T, i?: number) => (row as Record<string, unknown>).id as string ?? String(i ?? 0));
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<SortDir>(null);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);

  /* ── sorting ───────────────────────────────────────── */
  const handleSort = useCallback(
    (key: string) => {
      if (sortKey === key) {
        setSortDir((d) => (d === "asc" ? "desc" : d === "desc" ? null : "asc"));
        if (sortDir === "desc") setSortKey(null);
      } else {
        setSortKey(key);
        setSortDir("asc");
      }
      setPage(0);
    },
    [sortKey, sortDir],
  );

  /* ── resolve cell value helper ──────────────────── */
  const resolveCell = useCallback(
    (col: Column<T>, row: T): React.ReactNode => {
      if (col.render) return col.render(row);
      if (col.accessor) return col.accessor(row);
      return (row as Record<string, unknown>)[col.key] as React.ReactNode;
    },
    [],
  );

  /* ── filtering & searching ─────────────────────────── */
  const filtered = useMemo(() => {
    if (!search) return data;
    const q = search.toLowerCase();
    return data.filter((row) =>
      columns.some((col) => {
        const val = resolveCell(col, row);
        return String(val ?? "")
          .toLowerCase()
          .includes(q);
      }),
    );
  }, [data, search, columns, resolveCell]);

  /* ── sorted ────────────────────────────────────────── */
  const sorted = useMemo(() => {
    if (!sortKey || !sortDir) return filtered;
    const col = columns.find((c) => c.key === sortKey);
    if (!col?.sortValue && !col?.sortable) return filtered;
    const mult = sortDir === "asc" ? 1 : -1;
    return [...filtered].sort((a, b) => {
      if (col.sortValue) {
        const va = col.sortValue(a);
        const vb = col.sortValue(b);
        if (typeof va === "number" && typeof vb === "number") return (va - vb) * mult;
        return String(va).localeCompare(String(vb)) * mult;
      }
      const va = String((a as Record<string, unknown>)[col.key] ?? "");
      const vb = String((b as Record<string, unknown>)[col.key] ?? "");
      return va.localeCompare(vb) * mult;
    });
  }, [filtered, sortKey, sortDir, columns]);

  /* ── pagination ────────────────────────────────────── */
  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const paged = sorted.slice(page * pageSize, (page + 1) * pageSize);

  const SortIcon = ({ colKey }: { colKey: string }) => {
    if (sortKey !== colKey || !sortDir)
      return <ChevronDown className="h-3 w-3 opacity-30" />;
    return sortDir === "asc" ? (
      <ChevronUp className="h-3 w-3 text-neutral-700" />
    ) : (
      <ChevronDown className="h-3 w-3 text-neutral-700" />
    );
  };

  return (
    <div className={`flex flex-col gap-3 ${className}`}>
      {/* search bar */}
      {searchable && (
        <div className="relative max-w-xs">
          <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-neutral-500" />
          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
            placeholder="Filter rows…"
            className="input-field pl-8 py-1.5 text-xs"
          />
        </div>
      )}

      {/* table */}
      <div className="overflow-x-auto rounded-lg border border-neutral-200">
        <table className="data-table">
          <thead className={stickyHeader ? "sticky top-0 z-10" : ""}>
            <tr>
              {columns.map((col) => (
                <th
                  key={col.key}
                  style={col.width ? { width: col.width } : undefined}
                  className="cursor-pointer select-none"
                  onClick={() => (col.sortValue || col.sortable) && handleSort(col.key)}
                >
                  <span className="inline-flex items-center gap-1">
                    {col.header}
                    {(col.sortValue || col.sortable) && <SortIcon colKey={col.key} />}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {paged.length === 0 ? (
              <tr>
                <td
                  colSpan={columns.length}
                  className="py-10 text-center text-sm text-neutral-500"
                >
                  {emptyMessage}
                </td>
              </tr>
            ) : (
              paged.map((row, idx) => (
                <tr
                  key={keyExtractor(row, idx)}
                  onClick={() => onRowClick?.(row)}
                  className={onRowClick ? "cursor-pointer" : ""}
                >
                  {columns.map((col) => (
                    <td key={col.key}>{resolveCell(col, row)}</td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* pagination */}
      {sorted.length > pageSize && (
        <div className="flex items-center justify-between text-xs text-neutral-500">
          <span>
            {page * pageSize + 1}–{Math.min((page + 1) * pageSize, sorted.length)} of{" "}
            {sorted.length}
          </span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setPage(0)}
              disabled={page === 0}
              className="btn-ghost p-1 disabled:opacity-30"
            >
              <ChevronsLeft className="h-4 w-4" />
            </button>
            <button
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              disabled={page === 0}
              className="btn-ghost p-1 disabled:opacity-30"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="px-2">
              Page {page + 1} of {totalPages}
            </span>
            <button
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
              disabled={page >= totalPages - 1}
              className="btn-ghost p-1 disabled:opacity-30"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
            <button
              onClick={() => setPage(totalPages - 1)}
              disabled={page >= totalPages - 1}
              className="btn-ghost p-1 disabled:opacity-30"
            >
              <ChevronsRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
