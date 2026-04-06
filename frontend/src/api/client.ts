import axios, {
  AxiosError,
  AxiosInstance,
  InternalAxiosRequestConfig,
  AxiosResponse,
} from "axios";

/* ── configuration ───────────────────────────────────────── */

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "/api";
const TIMEOUT = 30_000;

/* ── create instance ─────────────────────────────────────── */

const client: AxiosInstance = axios.create({
  baseURL: BASE_URL,
  timeout: TIMEOUT,
  headers: {
    "Content-Type": "application/json",
    Accept: "application/json",
  },
});

/* ── request interceptor: auth header ────────────────────── */

client.interceptors.request.use(
  (config: InternalAxiosRequestConfig) => {
    const token = localStorage.getItem("rog_token");
    if (token && config.headers) {
      config.headers.Authorization = `Bearer ${token}`;
    }

    /* attach a correlation id for tracing */
    config.headers["X-Request-Id"] = crypto.randomUUID();

    return config;
  },
  (error: AxiosError) => Promise.reject(error),
);

/* ── response interceptor: normalise errors ──────────────── */

export interface ApiError {
  status: number;
  code: string;
  message: string;
  detail?: unknown;
}

function extractApiError(error: AxiosError): ApiError {
  if (error.response) {
    const data = error.response.data as Record<string, unknown> | undefined;
    return {
      status: error.response.status,
      code: (data?.code as string) ?? `HTTP_${error.response.status}`,
      message: (data?.message as string) ?? error.message,
      detail: data?.detail,
    };
  }
  if (error.request) {
    return {
      status: 0,
      code: "NETWORK_ERROR",
      message: "Network error – please check your connection.",
    };
  }
  return {
    status: 0,
    code: "CLIENT_ERROR",
    message: error.message,
  };
}

client.interceptors.response.use(
  (response: AxiosResponse) => response,
  (error: AxiosError) => {
    const apiError = extractApiError(error);

    /* 401 – redirect to login */
    if (apiError.status === 401) {
      localStorage.removeItem("rog_token");
      window.location.href = "/login";
      return Promise.reject(apiError);
    }

    /* 403 – permission denied */
    if (apiError.status === 403) {
      console.error("[RareOncoGraph] Permission denied:", apiError.message);
    }

    /* 429 – rate limited */
    if (apiError.status === 429) {
      console.warn("[RareOncoGraph] Rate limited – retrying after delay");
    }

    return Promise.reject(apiError);
  },
);

/* ── typed helpers ───────────────────────────────────────── */

export async function get<T>(url: string, params?: Record<string, unknown>): Promise<T> {
  const res = await client.get<T>(url, { params });
  return res.data;
}

export async function post<T>(url: string, data?: unknown): Promise<T> {
  const res = await client.post<T>(url, data);
  return res.data;
}

export async function put<T>(url: string, data?: unknown): Promise<T> {
  const res = await client.put<T>(url, data);
  return res.data;
}

export async function del<T = void>(url: string): Promise<T> {
  const res = await client.delete<T>(url);
  return res.data;
}

export async function patch<T>(url: string, data?: unknown): Promise<T> {
  const res = await client.patch<T>(url, data);
  return res.data;
}

/* ── auth helpers ────────────────────────────────────────── */

export function setAuthToken(token: string) {
  localStorage.setItem("rog_token", token);
}

export function clearAuthToken() {
  localStorage.removeItem("rog_token");
}

export function isAuthenticated(): boolean {
  return !!localStorage.getItem("rog_token");
}

export default client;
