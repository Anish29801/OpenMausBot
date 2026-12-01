// Manages a background local `ollama serve` daemon when OpenMausBot uses a local Ollama endpoint:
// starts it hidden (no terminal window on Windows, detached process group on POSIX), keeps external
// Ollama instances untouched, and stops owned process trees cleanly on release or server shutdown.
import { spawn, type ChildProcess } from "node:child_process";
import { augmentedPath, findCliCandidates, sealedFixture } from "../env-path.ts";
import { stopGroup } from "../group-exec.ts";
import { killCliTree } from "../procs.ts";
import { OLLAMA_PORT, ollamaOrigin } from "./ollama.ts";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const DEFAULT_START_TIMEOUT_MS = 30_000;
const DEFAULT_POLL_MS = 120;
const DEFAULT_PROBE_TIMEOUT_MS = 1_000;
const DEFAULT_RELEASE_GRACE_MS = 1_500;
const DEFAULT_STOP_TIMEOUT_MS = 2_500;
const STDERR_TAIL_LIMIT = 4_096;
export const DEFAULT_OLLAMA_KEEP_ALIVE = "30m";
const DEFAULT_WARM_TIMEOUT_MS = 120_000;
const WARM_TTL_MS = 10 * 60_000;

export interface EnsureOllamaResult {
  running: boolean;
  started: boolean;
  owned: boolean;
  origin: string;
  reason?: "disabled" | "not-local" | "not-installed" | "exited" | "timeout";
}

export interface OllamaDaemonOptions {
  /** Override auto-start enablement check (used by tests when OMB_DISABLE_OLLAMA_AUTOSTART=1). */
  enabled?: boolean;
  /** Override binary resolution (defaults to findCliCandidates("ollama")). */
  resolveBinary?: () => string | null;
  /** Override child spawner for tests. */
  spawnImpl?: typeof spawn;
  /** Override fetch for readiness probes in tests. */
  fetchImpl?: typeof fetch;
  /** Override process-tree killer for tests. */
  stopProcess?: (child: ChildProcess, timeoutMs: number) => Promise<boolean>;
  /** Override synchronous fallback process-tree killer on process exit. */
  stopProcessSync?: (child: ChildProcess) => void;
  /** How long to wait for `/api/version` to answer after spawning `ollama serve`. */
  startTimeoutMs?: number;
  /** Delay between `/api/version` readiness polls. */
  pollMs?: number;
  /** Delay before stopping an owned daemon when the last ref is released (allows quick config reloads). */
  releaseGraceMs?: number;
  /** Base environment passed to `ollama serve`. */
  env?: NodeJS.ProcessEnv;
  /** Optional stderr diagnostic sink when `ollama serve` exits before becoming ready. */
  log?: (line: string) => void;
}

interface ManagedEntry {
  key: string;
  origin: string;
  child: ChildProcess;
  refs: number;
  stopTimer?: ReturnType<typeof setTimeout>;
  stopProcess: (child: ChildProcess, timeoutMs: number) => Promise<boolean>;
  stopProcessSync: (child: ChildProcess) => void;
}

const managed = new Map<string, ManagedEntry>();
const inflight = new Map<string, Promise<EnsureOllamaResult>>();
const warmedModels = new Map<string, number>();
const warmingModels = new Map<string, Promise<boolean>>();
let exitHookRegistered = false;

function registerExitHook(): void {
  if (exitHookRegistered) return;
  exitHookRegistered = true;
  process.once("exit", () => {
    for (const entry of managed.values()) {
      if (entry.stopTimer) clearTimeout(entry.stopTimer);
      try { entry.stopProcessSync(entry.child); } catch {}
    }
    managed.clear();
  });
}

function normalizedHost(rawHost: string): string {
  return rawHost.replace(/^\[|\]$/g, "").toLowerCase();
}

/** True when `url` points at Ollama on this computer (loopback only). */
export function isLocalOllamaOrigin(url: string): boolean {
  try {
    const parsed = new URL(ollamaOrigin(url));
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    return LOOPBACK_HOSTS.has(normalizedHost(parsed.hostname));
  } catch {
    return false;
  }
}

/** Canonical port key so `http://127.0.0.1:11434` and `http://localhost:11434` share one daemon entry. */
export function localOllamaKey(url: string): string | null {
  if (!isLocalOllamaOrigin(url)) return null;
  const parsed = new URL(ollamaOrigin(url));
  const port = parsed.port || (parsed.protocol === "https:" ? "443" : "80");
  return `loopback:${port}`;
}

export function ollamaAutoStartEnabled(options?: Pick<OllamaDaemonOptions, "enabled">): boolean {
  if (options?.enabled !== undefined) return options.enabled;
  return process.env.OMB_DISABLE_OLLAMA_AUTOSTART !== "1";
}

export function resolveOllamaBinary(): string | null {
  if (sealedFixture()) return null;
  const candidates = findCliCandidates("ollama");
  return candidates[0] ?? null;
}

async function probesAsOllama(origin: string, fetchImpl: typeof fetch, timeoutMs = DEFAULT_PROBE_TIMEOUT_MS): Promise<boolean> {
  try {
    const response = await fetchImpl(`${origin}/api/version`, { redirect: "error", signal: AbortSignal.timeout(timeoutMs) });
    if (!response.ok) return false;
    const body = await response.json().catch(() => null) as { version?: unknown } | null;
    return typeof body?.version === "string" && body.version.trim().length > 0;
  } catch {
    return false;
  }
}

function defaultStopProcess(child: ChildProcess, timeoutMs: number): Promise<boolean> {
  return killCliTree(child, timeoutMs).catch(() => false);
}

function defaultStopProcessSync(child: ChildProcess): void {
  stopGroup(child, 500);
}

function childAlive(child: ChildProcess): boolean {
  return (child.exitCode ?? null) === null && (child.signalCode ?? null) === null;
}

function ollamaServeHost(origin: string, baseEnv: NodeJS.ProcessEnv): string | undefined {
  if (baseEnv.OLLAMA_HOST) return undefined;
  try {
    const parsed = new URL(origin);
    const port = parsed.port || OLLAMA_PORT;
    const host = normalizedHost(parsed.hostname) === "::1" ? "[::1]" : "127.0.0.1";
    return `${host}:${port}`;
  } catch {
    return undefined;
  }
}

async function stopEntry(entry: ManagedEntry, timeoutMs = DEFAULT_STOP_TIMEOUT_MS): Promise<boolean> {
  if (entry.stopTimer) {
    clearTimeout(entry.stopTimer);
    entry.stopTimer = undefined;
  }
  if (managed.get(entry.key) === entry) managed.delete(entry.key);
  if (!childAlive(entry.child)) return true;
  return entry.stopProcess(entry.child, timeoutMs);
}

async function waitForReadyOrExit(
  origin: string,
  child: ChildProcess,
  fetchImpl: typeof fetch,
  startTimeoutMs: number,
  pollMs: number,
): Promise<"ready" | "exited" | "timeout"> {
  let spawnError = false;
  let exited = false;
  const onError = () => { spawnError = true; exited = true; };
  const onExit = () => { exited = true; };
  child.once("error", onError);
  child.once("exit", onExit);
  const deadline = Date.now() + startTimeoutMs;
  try {
    while (!exited && !spawnError && childAlive(child)) {
      if (await probesAsOllama(origin, fetchImpl)) return "ready";
      if (exited || spawnError || !childAlive(child)) break;
      const remaining = deadline - Date.now();
      if (remaining <= 0) return (await probesAsOllama(origin, fetchImpl)) ? "ready" : "timeout";
      await new Promise((resolve) => setTimeout(resolve, Math.min(pollMs, remaining)));
    }
    // Another Ollama process may have just bound the port while our spawn exited on EADDRINUSE.
    if (await probesAsOllama(origin, fetchImpl)) return "ready";
    return "exited";
  } finally {
    child.off("error", onError);
    child.off("exit", onExit);
  }
}

async function startOrAttach(
  origin: string,
  key: string,
  acquire: boolean,
  options: OllamaDaemonOptions,
): Promise<EnsureOllamaResult> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const stopProcess = options.stopProcess ?? defaultStopProcess;
  const stopProcessSync = options.stopProcessSync ?? defaultStopProcessSync;
  const existing = managed.get(key);
  if (existing && childAlive(existing.child)) {
    if (acquire && existing.stopTimer) {
      clearTimeout(existing.stopTimer);
      existing.stopTimer = undefined;
    }
    if (acquire) existing.refs += 1;
    if (await probesAsOllama(origin, fetchImpl)) {
      return { running: true, started: false, owned: true, origin };
    }
  } else if (existing) {
    managed.delete(key);
  }

  if (await probesAsOllama(origin, fetchImpl)) {
    return { running: true, started: false, owned: false, origin };
  }

  if (!ollamaAutoStartEnabled(options)) {
    return { running: false, started: false, owned: false, origin, reason: "disabled" };
  }

  const binary = (options.resolveBinary ?? resolveOllamaBinary)();
  if (!binary) {
    return { running: false, started: false, owned: false, origin, reason: "not-installed" };
  }

  const baseEnv = options.env ?? process.env;
  const serveHost = ollamaServeHost(origin, baseEnv);
  const env: NodeJS.ProcessEnv = {
    ...baseEnv,
    PATH: baseEnv.PATH ?? augmentedPath(),
    OLLAMA_FLASH_ATTENTION: baseEnv.OLLAMA_FLASH_ATTENTION ?? "1",
    OLLAMA_KV_CACHE_TYPE: baseEnv.OLLAMA_KV_CACHE_TYPE ?? "q8_0",
    OLLAMA_KEEP_ALIVE: baseEnv.OLLAMA_KEEP_ALIVE ?? DEFAULT_OLLAMA_KEEP_ALIVE,
    ...(serveHost ? { OLLAMA_HOST: serveHost } : {}),
  };

  const spawnImpl = options.spawnImpl ?? spawn;
  let child: ChildProcess;
  try {
    child = spawnImpl(binary, ["serve"], {
      env,
      stdio: ["ignore", "ignore", "pipe"],
      // Windows: never flash a console window; POSIX: own group so stopGroup/killCliTree reaps runners cleanly.
      windowsHide: true,
      detached: process.platform !== "win32",
    });
  } catch {
    return { running: false, started: false, owned: false, origin, reason: "exited" };
  }

  let stderrTail = "";
  child.stderr?.setEncoding("utf8").on("data", (chunk: string) => {
    stderrTail = (stderrTail + chunk).slice(-STDERR_TAIL_LIMIT);
  });
  child.unref?.();
  registerExitHook();

  const entry: ManagedEntry = {
    key,
    origin,
    child,
    refs: acquire ? 1 : 0,
    stopProcess,
    stopProcessSync,
  };
  managed.set(key, entry);
  child.once("exit", () => {
    if (entry.stopTimer) {
      clearTimeout(entry.stopTimer);
      entry.stopTimer = undefined;
    }
    if (managed.get(key) === entry) managed.delete(key);
  });

  const outcome = await waitForReadyOrExit(
    origin,
    child,
    fetchImpl,
    options.startTimeoutMs ?? DEFAULT_START_TIMEOUT_MS,
    options.pollMs ?? DEFAULT_POLL_MS,
  );
  if (outcome === "ready") {
    const stillOwned = managed.get(key) === entry && childAlive(child);
    return { running: true, started: stillOwned, owned: stillOwned, origin };
  }

  if (stderrTail.trim()) options.log?.(`ollama serve failed to start: ${stderrTail.trim()}`);
  await stopEntry(entry);
  return { running: false, started: false, owned: false, origin, reason: outcome };
}

/** Ensures a local Ollama server at `url` is running (starting `ollama serve` hidden in the background if needed). */
export async function ensureOllamaRunning(url: string, options: OllamaDaemonOptions = {}): Promise<EnsureOllamaResult> {
  const origin = ollamaOrigin(url);
  const key = localOllamaKey(origin);
  if (!key) return { running: false, started: false, owned: false, origin, reason: "not-local" };
  const pending = inflight.get(key);
  if (pending) return pending.then((result) => ({ ...result, origin }));
  const run = startOrAttach(origin, key, false, options).finally(() => {
    if (inflight.get(key) === run) inflight.delete(key);
  });
  inflight.set(key, run);
  return run;
}

/** Acquires a lifecycle lease on a local Ollama server and starts it in the background if needed. */
export async function acquireOllama(url: string, options: OllamaDaemonOptions = {}): Promise<EnsureOllamaResult> {
  const origin = ollamaOrigin(url);
  const key = localOllamaKey(origin);
  if (!key) return { running: false, started: false, owned: false, origin, reason: "not-local" };
  const pending = inflight.get(key);
  if (pending) {
    const result = await pending;
    const entry = managed.get(key);
    if (entry && childAlive(entry.child)) {
      if (entry.stopTimer) {
        clearTimeout(entry.stopTimer);
        entry.stopTimer = undefined;
      }
      entry.refs += 1;
      return { ...result, origin, owned: true };
    }
    if (result.running) return { ...result, origin };
  }
  const run = startOrAttach(origin, key, true, options).finally(() => {
    if (inflight.get(key) === run) inflight.delete(key);
  });
  inflight.set(key, run);
  return run;
}

/** Releases a lease acquired via `acquireOllama`. Stops the owned Ollama daemon once no leases remain. */
export async function releaseOllama(
  url: string,
  options: { immediate?: boolean; releaseGraceMs?: number; stopTimeoutMs?: number } = {},
): Promise<boolean> {
  const key = localOllamaKey(url);
  if (!key) return false;
  const pending = inflight.get(key);
  if (pending) await pending.catch(() => {});
  const entry = managed.get(key);
  if (!entry) return false;
  if (entry.refs > 0) entry.refs -= 1;
  if (entry.refs > 0) return false;
  if (options.immediate) return stopEntry(entry, options.stopTimeoutMs);
  if (!entry.stopTimer) {
    const graceMs = options.releaseGraceMs ?? DEFAULT_RELEASE_GRACE_MS;
    entry.stopTimer = setTimeout(() => {
      entry.stopTimer = undefined;
      if (entry.refs === 0 && managed.get(key) === entry) {
        void stopEntry(entry, options.stopTimeoutMs);
      }
    }, graceMs);
    entry.stopTimer.unref?.();
  }
  return true;
}

/** Preloads a local Ollama model into memory in the background so the first turn avoids cold-load latency. */
export async function warmOllamaModel(
  url: string,
  model: string,
  options: {
    enabled?: boolean;
    fetchImpl?: typeof fetch;
    keepAlive?: string;
    timeoutMs?: number;
    env?: NodeJS.ProcessEnv;
    force?: boolean;
  } = {},
): Promise<boolean> {
  const trimmedModel = model.trim();
  if (!trimmedModel || !ollamaAutoStartEnabled(options)) return false;
  if (!options.fetchImpl && sealedFixture()) return false;
  const origin = ollamaOrigin(url);
  if (!localOllamaKey(origin)) return false;
  const cacheKey = `${origin}\n${trimmedModel}`;
  if (!options.force) {
    const warmedAt = warmedModels.get(cacheKey);
    if (warmedAt !== undefined && Date.now() - warmedAt < WARM_TTL_MS) return true;
  }
  const existing = warmingModels.get(cacheKey);
  if (existing) return existing;
  const fetchImpl = options.fetchImpl ?? fetch;
  const baseEnv = options.env ?? process.env;
  const keepAlive = options.keepAlive ?? (baseEnv.OLLAMA_KEEP_ALIVE?.trim() || DEFAULT_OLLAMA_KEEP_ALIVE);
  const timeoutMs = options.timeoutMs ?? DEFAULT_WARM_TIMEOUT_MS;
  const run = (async () => {
    try {
      const response = await fetchImpl(`${origin}/api/chat`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: trimmedModel, messages: [], stream: false, keep_alive: keepAlive }),
        redirect: "error",
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!response.ok) return false;
      warmedModels.set(cacheKey, Date.now());
      return true;
    } catch {
      return false;
    }
  })().finally(() => {
    if (warmingModels.get(cacheKey) === run) warmingModels.delete(cacheKey);
  });
  warmingModels.set(cacheKey, run);
  return run;
}

export function forgetWarmedOllamaModels(): void {
  warmedModels.clear();
}

/** Stops every local Ollama process started by this server immediately. */
export async function stopAllManagedOllama(timeoutMs = DEFAULT_STOP_TIMEOUT_MS): Promise<void> {
  await Promise.allSettled(inflight.values());
  const entries = [...managed.values()];
  await Promise.allSettled(entries.map((entry) => stopEntry(entry, timeoutMs)));
  warmedModels.clear();
}

export function managedOllamaCount(): number {
  return managed.size;
}
