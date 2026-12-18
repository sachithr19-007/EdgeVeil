import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
  },
  server: {
    proxy: {
      "/health": "http://127.0.0.1:5000",
      "/api": "http://127.0.0.1:5000",
    },
  },
});