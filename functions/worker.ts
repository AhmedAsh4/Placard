import type { ExportedHandler, Fetcher } from "@cloudflare/workers-types";
import { handleImageProxy } from "./api/img";

export interface WorkerEnv {
  ASSETS?: Fetcher;
}

const worker: ExportedHandler<WorkerEnv> = {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname === "/api/img") {
      return handleImageProxy(request, (promise) => ctx.waitUntil(promise));
    }
    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response("Not Found", { status: 404 });
  },
};

export default worker;
