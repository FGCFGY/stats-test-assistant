import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // 开发期同源代理，生产期由 FastAPI 托管 dist，前端始终用相对路径
      "/api": { target: "http://127.0.0.1:8000" },
    },
  },
});
