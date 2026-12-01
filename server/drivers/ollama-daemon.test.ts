import { EventEmitter } from "node:events";
import type { ChildProcess } from "node:child_process";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ProviderRegistry } from "../harness/registry.ts";
import { OpenAICompatDriver } from "./openai-compat.ts";
import * as ollamaDaemon from "./ollama-daemon.ts";
import {
  acquireOllama,
  ensureOllamaRunning,
  forgetWarmedOllamaModels,
  isLocalOllamaOrigin,
  localOllamaKey,
  managedOllamaCount,
  releaseOllama,
  stopAllManagedOllama,
  warmOllamaModel,
} from "./ollama-daemon.ts";

class FakeChild extends EventEmitter {
  pid = Math.floor(Math.random() * 50_000) + 10_000;
  exitCode: number | null = null;
  signalCode: NodeJS.Signals | null = null;
  stderr = new PassThrough();
  unref = vi.fn();

  finish(code = 0, signal: NodeJS.Signals | null = null): void {
    this.exitCode = code;
    this.signalCode = signal;
    this.stderr.end();
    this.emit("exit", code, signal);
  }
}

afterEach(async () => {
  await stopAllManagedOllama(500);
});

describe("local Ollama origin helpers", () => {
  it("recognizes loopback origins and collapses localhost/127.0.0.1/::1 by port", () => {
    expect(isLocalOllamaOrigin("http://127.0.0.1:11434/v1")).toBe(true);
    expect(isLocalOllamaOrigin("http://localhost:11434")).toBe(true);
    expect(isLocalOllamaOrigin("http://[::1]:11434/v1")).toBe(true);
    expect(isLocalOllamaOrigin("http://192.168.1.25:11434/v1")).toBe(false);
    expect(isLocalOllamaOrigin("https://openrouter.ai/api/v1")).toBe(false);
    expect(isLocalOllamaOrigin("not-a-url")).toBe(false);

    expect(localOllamaKey("http://127.0.0.1:11434/v1")).toBe("loopback:11434");
    expect(localOllamaKey("http://localhost:11434")).toBe("loopback:11434");
    expect(localOllamaKey("http://[::1]:11434")).toBe("loopback:11434");
    expect(localOllamaKey("http://192.168.1.25:11434")).toBeNull();
  });
});

describe("automatic background Ollama lifecycle", () => {
  it("refuses non-local URLs and respects auto-start disablement", async () => {
    expect(await ensureOllamaRunning("http://192.168.1.50:11434", { enabled: true })).toMatchObject({
      running: false,
      started: false,
      owned: false,
      reason: "not-local",
    });

    const spawnImpl = vi.fn();
    const fetchImpl = vi.fn<typeof fetch>(async () => {
      throw new Error("ECONNREFUSED");
    });
    expect(
      await ensureOllamaRunning("http://127.0.0.1:21434", {
        enabled: false,
        fetchImpl,
        spawnImpl: spawnImpl as never,
      }),
    ).toMatchObject({ running: false, started: false, owned: false, reason: "disabled" });
    expect(spawnImpl).not.toHaveBeenCalled();
  });

  it("leaves an already-running external Ollama untouched on release and shutdown", async () => {
    const spawnImpl = vi.fn();
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ version: "0.40.19" }), { status: 200 }));

    const result = await acquireOllama("http://127.0.0.1:21435", {
      enabled: true,
      fetchImpl,
      spawnImpl: spawnImpl as never,
      resolveBinary: () => "/usr/bin/ollama",
    });
    expect(result).toEqual({
      running: true,
      started: false,
      owned: false,
      origin: "http://127.0.0.1:21435",
    });
    expect(spawnImpl).not.toHaveBeenCalled();
    expect(managedOllamaCount()).toBe(0);
    expect(await releaseOllama("http://127.0.0.1:21435", { immediate: true })).toBe(false);
  });

  it("reports not-installed when the ollama binary cannot be found", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => {
      throw new Error("ECONNREFUSED");
    });
    const result = await ensureOllamaRunning("http://127.0.0.1:21436", {
      enabled: true,
      fetchImpl,
      resolveBinary: () => null,
    });
    expect(result).toMatchObject({
      running: false,
      started: false,
      owned: false,
      reason: "not-installed",
    });
  });

  it("starts ollama serve hidden in the background, coalesces concurrent leases, and stops on last release", async () => {
    let serving = false;
    let spawnedChild: FakeChild | null = null;
    const spawnCalls: Array<{ cmd: string; args: readonly string[]; options: Record<string, unknown> }> = [];
    const stopCalls: ChildProcess[] = [];

    const spawnImpl = vi.fn((cmd: string, args: readonly string[], options: Record<string, unknown>) => {
      spawnCalls.push({ cmd, args, options });
      const child = new FakeChild();
      spawnedChild = child;
      setTimeout(() => { serving = true; }, 30);
      return child as unknown as ChildProcess;
    });

    const fetchImpl = vi.fn<typeof fetch>(async () => {
      if (!serving) throw Object.assign(new Error("connect ECONNREFUSED"), { cause: { code: "ECONNREFUSED" } });
      return new Response(JSON.stringify({ version: "0.40.19" }), { status: 200 });
    });

    const stopProcess = vi.fn(async (child: ChildProcess) => {
      stopCalls.push(child);
      (child as unknown as FakeChild).finish(0);
      return true;
    });

    const opts = {
      enabled: true,
      resolveBinary: () => "C:\\Ollama\\ollama.exe",
      spawnImpl: spawnImpl as never,
      fetchImpl,
      stopProcess,
      pollMs: 10,
      startTimeoutMs: 2_000,
      env: {},
    };

    const [first, second] = await Promise.all([
      acquireOllama("http://127.0.0.1:21437/v1", opts),
      acquireOllama("http://localhost:21437", opts),
    ]);

    expect(first).toEqual({ running: true, started: true, owned: true, origin: "http://127.0.0.1:21437" });
    expect(second).toEqual({ running: true, started: true, owned: true, origin: "http://localhost:21437" });
    expect(spawnCalls).toHaveLength(1);
    expect(spawnCalls[0]!.cmd).toBe("C:\\Ollama\\ollama.exe");
    expect(spawnCalls[0]!.args).toEqual(["serve"]);
    expect(spawnCalls[0]!.options).toMatchObject({
      windowsHide: true,
      detached: process.platform !== "win32",
      stdio: ["ignore", "ignore", "pipe"],
    });
    expect(spawnCalls[0]!.options.env).toMatchObject({
      OLLAMA_HOST: "127.0.0.1:21437",
      OLLAMA_FLASH_ATTENTION: "1",
      OLLAMA_KV_CACHE_TYPE: "q8_0",
      OLLAMA_KEEP_ALIVE: "30m",
    });
    expect(managedOllamaCount()).toBe(1);

    // First release keeps the daemon alive for the second holder.
    expect(await releaseOllama("http://127.0.0.1:21437", { immediate: true })).toBe(false);
    expect(stopCalls).toHaveLength(0);
    expect(managedOllamaCount()).toBe(1);

    // Second release stops the daemon tree cleanly.
    expect(await releaseOllama("http://localhost:21437", { immediate: true })).toBe(true);
    expect(stopCalls).toEqual([spawnedChild]);
    expect(managedOllamaCount()).toBe(0);
  });

  it("cancels a pending grace-period stop when re-acquired during config reload", async () => {
    let serving = false;
    const stopProcess = vi.fn(async (child: ChildProcess) => {
      (child as unknown as FakeChild).finish(0);
      return true;
    });
    const opts = {
      enabled: true,
      resolveBinary: () => "ollama",
      spawnImpl: vi.fn(() => {
        const child = new FakeChild();
        setTimeout(() => { serving = true; }, 15);
        return child as unknown as ChildProcess;
      }) as never,
      fetchImpl: vi.fn<typeof fetch>(async () => {
        if (!serving) throw new Error("ECONNREFUSED");
        return new Response(JSON.stringify({ version: "0.40.19" }), { status: 200 });
      }),
      stopProcess,
      pollMs: 10,
      startTimeoutMs: 2_000,
    };

    await acquireOllama("http://127.0.0.1:21438", opts);
    await releaseOllama("http://127.0.0.1:21438", { releaseGraceMs: 60 });
    await acquireOllama("http://127.0.0.1:21438", opts);
    await new Promise((resolve) => setTimeout(resolve, 90));
    expect(stopProcess).not.toHaveBeenCalled();
    expect(managedOllamaCount()).toBe(1);

    await stopAllManagedOllama(500);
    expect(stopProcess).toHaveBeenCalledTimes(1);
    expect(managedOllamaCount()).toBe(0);
  });

  it("cleans up if the spawned process exits early or times out", async () => {
    const logs: string[] = [];
    const earlyChild = new FakeChild();
    const early = await ensureOllamaRunning("http://127.0.0.1:21439", {
      enabled: true,
      resolveBinary: () => "ollama",
      spawnImpl: vi.fn(() => {
        earlyChild.stderr.write("listen tcp 127.0.0.1:21439: bind failed");
        setTimeout(() => earlyChild.finish(1), 15);
        return earlyChild as unknown as ChildProcess;
      }) as never,
      fetchImpl: vi.fn<typeof fetch>(async () => {
        throw new Error("ECONNREFUSED");
      }),
      pollMs: 10,
      startTimeoutMs: 500,
      log: (line) => logs.push(line),
    });
    expect(early).toMatchObject({ running: false, started: false, owned: false, reason: "exited" });
    expect(logs[0]).toContain("bind failed");
    expect(managedOllamaCount()).toBe(0);

    const stopProcess = vi.fn(async (child: ChildProcess) => {
      (child as unknown as FakeChild).finish(0);
      return true;
    });
    const hung = await ensureOllamaRunning("http://127.0.0.1:21440", {
      enabled: true,
      resolveBinary: () => "ollama",
      spawnImpl: vi.fn(() => new FakeChild() as unknown as ChildProcess) as never,
      fetchImpl: vi.fn<typeof fetch>(async () => {
        throw new Error("ECONNREFUSED");
      }),
      stopProcess,
      pollMs: 10,
      startTimeoutMs: 40,
    });
    expect(hung).toMatchObject({ running: false, started: false, owned: false, reason: "timeout" });
    expect(stopProcess).toHaveBeenCalledTimes(1);
    expect(managedOllamaCount()).toBe(0);
  });

  it("warms local Ollama models once per TTL and respects overrides and disable flags", async () => {
    forgetWarmedOllamaModels();
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ done: true }), { status: 200 }));

    expect(await warmOllamaModel("https://api.openai.com/v1", "ministral-3:14b", { enabled: true, fetchImpl })).toBe(false);
    expect(await warmOllamaModel("http://127.0.0.1:11434", "ministral-3:14b", { enabled: false, fetchImpl })).toBe(false);
    expect(fetchImpl).not.toHaveBeenCalled();

    expect(await warmOllamaModel("http://127.0.0.1:11434", "ministral-3:14b", {
      enabled: true,
      fetchImpl,
      env: { OLLAMA_KEEP_ALIVE: "15m" },
    })).toBe(true);
    expect(await warmOllamaModel("http://127.0.0.1:11434", "ministral-3:14b", { enabled: true, fetchImpl })).toBe(true);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = fetchImpl.mock.calls[0]!;
    expect(url).toBe("http://127.0.0.1:11434/api/chat");
    expect(JSON.parse(String(init?.body))).toEqual({
      model: "ministral-3:14b",
      messages: [],
      stream: false,
      keep_alive: "15m",
    });

    forgetWarmedOllamaModels();
    expect(await warmOllamaModel("http://127.0.0.1:11434", "ministral-3:14b", { enabled: true, fetchImpl })).toBe(true);
    expect(fetchImpl).toHaveBeenCalledTimes(2);
  });

  it("acquires on OpenAICompatDriver startup and stops on ProviderRegistry.disposeAll()", async () => {
    const acquireSpy = vi.spyOn(ollamaDaemon, "acquireOllama").mockResolvedValue({
      running: false,
      started: false,
      owned: false,
      origin: "http://127.0.0.1:11434",
      reason: "disabled",
    });
    const releaseSpy = vi.spyOn(ollamaDaemon, "releaseOllama").mockResolvedValue(false);
    const stopAllSpy = vi.spyOn(ollamaDaemon, "stopAllManagedOllama").mockResolvedValue();

    const registry = new ProviderRegistry([OpenAICompatDriver]);
    try {
      await registry.load({
        ollama: {
          driver: "openai-compat",
          displayName: "Ollama",
          config: { url: "http://127.0.0.1:11434/v1", key: "ollama", catalog: "ollama", model: "qwen2.5:7b" },
        },
      });
      await new Promise((resolve) => setTimeout(resolve, 25));
      expect(acquireSpy).toHaveBeenCalledWith("http://127.0.0.1:11434");

      await registry.disposeAll();
      expect(releaseSpy).toHaveBeenCalledWith("http://127.0.0.1:11434");
      expect(stopAllSpy).toHaveBeenCalledTimes(1);
    } finally {
      acquireSpy.mockRestore();
      releaseSpy.mockRestore();
      stopAllSpy.mockRestore();
    }
  });
});
