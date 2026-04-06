import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const API_BASE = env.VITE_API_BASE_URL || "http://localhost:8000";

  return {
    plugins: [react()],

    resolve: {
      alias: {
        "@": path.resolve(__dirname, "./src"),
        "@components": path.resolve(__dirname, "./src/components"),
        "@pages": path.resolve(__dirname, "./src/pages"),
        "@api": path.resolve(__dirname, "./src/api"),
        "@store": path.resolve(__dirname, "./src/store"),
        "@styles": path.resolve(__dirname, "./src/styles"),
      },
    },

    server: {
      port: 3000,
      host: true,
      proxy: {
        "/api": {
          target: API_BASE,
          changeOrigin: true,
          secure: false,
          ws: true,
          rewrite: (p) => p.replace(/^\/api/, "/api/v1"),
        },
        "/ws": {
          target: API_BASE,
          ws: true,
          changeOrigin: true,
        },
      },
    },

    build: {
      outDir: "dist",
      sourcemap: true,
      rollupOptions: {
        output: {
          manualChunks: {
            vendor: ["react", "react-dom", "react-router-dom"],
            query: ["@tanstack/react-query", "axios"],
            three: ["three", "@react-three/fiber", "@react-three/drei"],
            graph: ["cytoscape", "cytoscape-fcose"],
            charts: ["recharts", "d3"],
            ui: ["@headlessui/react", "lucide-react", "zustand"],
          },
        },
      },
      chunkSizeWarningLimit: 1200,
    },

    optimizeDeps: {
      include: [
        "react",
        "react-dom",
        "react-router-dom",
        "@tanstack/react-query",
        "axios",
        "zustand",
        "cytoscape",
        "cytoscape-fcose",
        "recharts",
        "d3",
        "three",
        "@react-three/fiber",
        "@react-three/drei",
        "@headlessui/react",
        "lucide-react",
      ],
    },

    define: {
      __APP_VERSION__: JSON.stringify(process.env.npm_package_version),
    },
  };
});
