import React, { useState, useRef, useEffect, useCallback } from "react";
import { Search, X, Dna, Pill, Microscope, FlaskConical } from "lucide-react";
import { useSearchSuggestions } from "@/api/hooks";
import type { SearchSuggestion } from "@/api/types";
import { useNavigate } from "react-router-dom";

interface SearchBarProps {
  placeholder?: string;
  className?: string;
  onSelect?: (suggestion: SearchSuggestion) => void;
}

const typeIcons: Record<string, React.ReactNode> = {
  gene: <Dna className="h-4 w-4 text-neutral-700" />,
  drug: <Pill className="h-4 w-4 text-neutral-600" />,
  disease: <Microscope className="h-4 w-4 text-neutral-600" />,
  variant: <FlaskConical className="h-4 w-4 text-neutral-500" />,
};

const typeColors: Record<string, string> = {
  gene: "bg-neutral-100 text-neutral-700",
  drug: "bg-neutral-100 text-neutral-700",
  disease: "bg-neutral-100 text-neutral-600",
  variant: "bg-neutral-100 text-neutral-600",
};

export default function SearchBar({
  placeholder = "Search genes, diseases, drugs…",
  className = "",
  onSelect,
}: SearchBarProps) {
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [isOpen, setIsOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const navigate = useNavigate();

  /* debounce input */
  useEffect(() => {
    const t = setTimeout(() => setDebouncedQuery(query), 300);
    return () => clearTimeout(t);
  }, [query]);

  const { data: suggestions = [] } = useSearchSuggestions(debouncedQuery);

  /* close on outside click */
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (
        inputRef.current &&
        !inputRef.current.parentElement?.contains(e.target as Node)
      ) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, []);

  const handleSelect = useCallback(
    (suggestion: SearchSuggestion) => {
      setQuery("");
      setIsOpen(false);
      if (onSelect) {
        onSelect(suggestion);
      } else {
        const routes: Record<string, string> = {
          gene: `/graph?center=${suggestion.value}&type=gene`,
          disease: `/disease-packs?disease=${suggestion.value}`,
          drug: `/evidence?drug=${suggestion.value}`,
          variant: `/evidence?variant=${suggestion.value}`,
        };
        navigate(routes[suggestion.type] ?? `/graph?search=${suggestion.value}`);
      }
    },
    [onSelect, navigate],
  );

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (!isOpen || suggestions.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex((i) => (i + 1) % suggestions.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex((i) => (i - 1 + suggestions.length) % suggestions.length);
    } else if (e.key === "Enter" && activeIndex >= 0) {
      e.preventDefault();
      handleSelect(suggestions[activeIndex]);
    } else if (e.key === "Escape") {
      setIsOpen(false);
    }
  };

  return (
    <div className={`relative ${className}`}>
      <div className="relative">
        <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-neutral-500" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setIsOpen(true);
            setActiveIndex(-1);
          }}
          onFocus={() => query.length >= 2 && setIsOpen(true)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          className="input-field pl-9 pr-8"
          aria-label="Search"
          aria-expanded={isOpen}
          aria-autocomplete="list"
          role="combobox"
        />
        {query && (
          <button
            onClick={() => {
              setQuery("");
              setIsOpen(false);
              inputRef.current?.focus();
            }}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 hover:bg-neutral-100 rounded"
            aria-label="Clear search"
          >
            <X className="h-3.5 w-3.5 text-neutral-500" />
          </button>
        )}
      </div>

      {/* dropdown */}
      {isOpen && suggestions.length > 0 && (
        <ul
          ref={listRef}
          role="listbox"
          className="absolute z-50 mt-1 w-full max-h-72 overflow-auto rounded-lg border border-neutral-200 bg-white shadow-xl"
        >
          {suggestions.map((s, idx) => (
            <li
              key={`${s.type}-${s.value}`}
              role="option"
              aria-selected={idx === activeIndex}
              onMouseEnter={() => setActiveIndex(idx)}
              onClick={() => handleSelect(s)}
              className={`flex items-center gap-3 px-3 py-2 cursor-pointer text-sm transition-colors ${
                idx === activeIndex ? "bg-neutral-100 text-neutral-900" : "text-neutral-600 hover:bg-neutral-50"
              }`}
            >
              {typeIcons[s.type]}
              <div className="flex-1 min-w-0">
                <span className="font-medium">{s.label}</span>
                {s.description && (
                  <span className="ml-2 text-xs text-neutral-500 truncate">
                    {s.description}
                  </span>
                )}
              </div>
              <span className={`badge text-xxs ${typeColors[s.type]}`}>
                {s.type}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
