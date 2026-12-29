// Observational memory background worker short-circuit guard:
// When pi-observational-memory triggers consolidation (observer, reflector, dropper)
// on a session where an Antigravity model is active, it runs agentLoop with
// caller-private tools (record_observations, record_reflections, drop_observations).
// Antigravity models run in a closed loop on the backend process and cannot execute
// caller-scoped tools. Dispatching to agy causes the model to perceive missing tools
// and autonomously run runaway disk-search loops (find, grep, sed).
//
// streamSimple must detect these worker tools via getCurrentTools(context.messages),
// log a warning, and finalize immediately with "stop" without driving any backend turns.
//
// Run: npx vitest run packages/pi-antigravity-bridge/tests/provider-observational-memory.test.ts

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { beforeEach, describe, it } from "vitest";
import {
	normalizeContext,
	type Api,
	type Model,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
	CALLER_SCOPED_TOOL_NOTE,
	NO_TOOLS_WORKER_NOTE,
	TOOL_PRIORITY_NOTE,
	ToolRoundTrips,
	createStreamSimple,
	hasCallerScopedTools,
	isAllowedCallerScopedPermission,
	isEphemeralSideCall,
	isObservationalMemoryContext,
	_resetObservationalMemoryWarnedForTesting,
} from "../src/provider.ts";
import { isDerivedSessionId, SessionStore } from "../src/sessions.ts";
import type { DriverActivity, DriverTurnRequest, TurnDriver, TurnHandle, TurnOutcome } from "../src/driver-types.ts";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.8 Flash",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

function tmpStorePath(): string {
	return path.join(fs.mkdtempSync(path.join(os.tmpdir(), "agy-om-")), "sessions.json");
}

function fakeDriver(seen: { calls: number }) {
	const fakeHandle = {
		id: "fake-turn",
		outcome: Promise.resolve({ status: "OK" as const, response: "ok", finished: true, aborted: false }),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	};
	return {
		get activeHandle() {
			return fakeHandle;
		},
		run: async (_req: DriverTurnRequest) => {
			seen.calls++;
			return fakeHandle;
		},
	};
}

describe("Observational Memory short-circuit guard", () => {
	beforeEach(() => {
		_resetObservationalMemoryWarnedForTesting();
	});

	it("identifies contexts declaring record_observations, record_reflections, or drop_observations", () => {
		const omContext: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "You are the observer.",
					timestamp: Date.now(),
					toolsAdded: [
						{
							name: "record_observations",
							description: "Record new durable observations",
							parameters: { type: "object" },
						},
					],
				},
				{
					role: "user",
					content: "Compress the conversation chunk into observations.",
					timestamp: Date.now(),
				},
			],
		});

		assert.equal(isObservationalMemoryContext(omContext), true);

		const normalContext: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "You are a coding assistant.",
					timestamp: Date.now(),
					toolsAdded: [
						{
							name: "read",
							description: "Read file",
							parameters: { type: "object" },
						},
					],
				},
				{
					role: "user",
					content: "Help me debug this issue.",
					timestamp: Date.now(),
				},
			],
		});

		assert.equal(isObservationalMemoryContext(normalContext), false);
	});

	it("short-circuits streamSimple without invoking driver when OM tools are declared", async () => {
		const store = new SessionStore(tmpStorePath());
		const seen = { calls: 0 };
		const logged: Array<{ level: string; msg: string; data?: unknown }> = [];
		const driver = fakeDriver(seen);

		const streamSimple = createStreamSimple({
			entries: [],
			store,
			driver: driver as any,
			roundTrips: new ToolRoundTrips(driver as any),
			log: (msg, data, level) => {
				logged.push({ level: level ?? "info", msg, data });
			},
		});

		const omContext: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "System prompt",
					timestamp: Date.now(),
					toolsAdded: [
						{
							name: "record_observations",
							description: "Record observations",
							parameters: { type: "object" },
						},
					],
				},
				{
					role: "user",
					content: "Please extract observations.",
					timestamp: Date.now(),
				},
			],
		});

		const stream = streamSimple(model, omContext);
		const result = await stream.result();

		// Never called the underlying driver
		assert.equal(seen.calls, 0, "Driver must not be called for OM worker turns");

		// Stream completed cleanly with stop reason "stop"
		assert.equal(result.stopReason, "stop");
		assert.equal(result.content.length, 0);

		// Warning was logged
		const warnEntry = logged.find((l) => l.level === "warn" && l.msg === "turn-warning");
		assert.ok(warnEntry, "A warning should be logged for OM mismatch");
		assert.equal((warnEntry.data as any)?.reason, "observational-memory-unsupported");
	});

	it("warns only once across multiple short-circuited turns in the same process", async () => {
		const store = new SessionStore(tmpStorePath());
		const seen = { calls: 0 };
		const logged: Array<{ level: string; msg: string }> = [];
		const driver = fakeDriver(seen);

		const streamSimple = createStreamSimple({
			entries: [],
			store,
			driver: driver as any,
			roundTrips: new ToolRoundTrips(driver as any),
			log: (msg, _data, level) => {
				logged.push({ level: level ?? "info", msg });
			},
		});

		const omContext: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "System prompt",
					timestamp: Date.now(),
					toolsAdded: [
						{
							name: "record_reflections",
							description: "Record reflections",
							parameters: { type: "object" },
						},
					],
				},
				{
					role: "user",
					content: "Please extract reflections.",
					timestamp: Date.now(),
				},
			],
		});

		// Call 1
		const res1 = await streamSimple(model, omContext).result();
		assert.equal(res1.stopReason, "stop");

		// Call 2
		const res2 = await streamSimple(model, omContext).result();
		assert.equal(res2.stopReason, "stop");

		assert.equal(seen.calls, 0);

		// Exactly one warning logged across both calls
		const warnings = logged.filter((l) => l.level === "warn" && l.msg === "turn-warning");
		assert.equal(warnings.length, 1, "Warning must be emitted only once per process");
	});

	it("detects arbitrary caller-scoped tools when hasRegisteredTool is provided", () => {
		const registered = new Set(["read", "bash"]);
		const privateCtx: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "Review worker",
					timestamp: Date.now(),
					toolsAdded: [
						{ name: "submit_finding", description: "Submit finding", parameters: { type: "object" } },
					],
				},
				{ role: "user", content: "Review this diff.", timestamp: Date.now() },
			],
		});
		const registeredCtx: TranscriptContext = normalizeContext({
			messages: [
				{
					role: "system",
					content: "Main chat",
					timestamp: Date.now(),
					toolsAdded: [
						{ name: "read", description: "Read file", parameters: { type: "object" } },
					],
				},
				{ role: "user", content: "Read foo.ts", timestamp: Date.now() },
			],
		});

		assert.equal(hasCallerScopedTools(privateCtx, (n) => registered.has(n)), true);
		assert.equal(hasCallerScopedTools(registeredCtx, (n) => registered.has(n)), false);
	});

	it("runs caller-scoped tools on an isolated ACP worker lane across toolUse -> toolResult", async () => {
		const store = new SessionStore(tmpStorePath());
		const mainSeen = { calls: 0 };
		const mainDriver = fakeDriver(mainSeen);
		const mainRoundTrips = new ToolRoundTrips(mainDriver as any);

		// Scripted worker driver that supports pushExternal + reentry() for a single parked turn.
		const workerRequests: DriverTurnRequest[] = [];
		let activeWorkerHandle: TurnHandle | null = null;
		let finishOutcome!: (o: TurnOutcome) => void;
		const queue: Array<DriverActivity | null> = [];
		const waiters: Array<(a: DriverActivity | null) => void> = [];
		const pushActivity = (a: DriverActivity | null) => {
			const w = waiters.shift();
			if (w) w(a);
			else queue.push(a);
		};
		const workerDriver: TurnDriver = {
			get state() {
				return activeWorkerHandle ? "running" : "idle";
			},
			get activeHandle() {
				return activeWorkerHandle;
			},
			snapshot() {
				return { state: activeWorkerHandle ? "running" : "idle", conversationId: "worker-conv-1" } as any;
			},
			reentry() {
				return activeWorkerHandle;
			},
			kickIdle() {},
			onTurnEnd: undefined,
			async run(req: DriverTurnRequest): Promise<TurnHandle> {
				workerRequests.push(req);
				const outcome = new Promise<TurnOutcome>((r) => {
					finishOutcome = r;
				});
				const handle: TurnHandle = {
					id: "worker-turn-1",
					outcome,
					next: () => {
						if (queue.length > 0) return Promise.resolve(queue.shift()!);
						return new Promise<DriverActivity | null>((r) => waiters.push(r));
					},
					pushExternal: (a) => pushActivity(a),
				};
				activeWorkerHandle = handle;
				return handle;
			},
			async close() {},
		};
		const workerRoundTrips = new ToolRoundTrips(workerDriver, undefined, {
			escalateAfterMs: 0,
		});
		const workerStreamSimple = createStreamSimple({
			entries: [],
			store,
			acpDriver: workerDriver,
			roundTrips: workerRoundTrips,
			engine: "acp",
			callerScopedWorker: true,
		});
		const streamSimple = createStreamSimple({
			entries: [],
			store,
			acpDriver: mainDriver as any,
			roundTrips: mainRoundTrips,
			engine: "acp",
			hasRegisteredTool: (n) => n === "read" || n === "bash",
			callerScopedStreamSimple: (m, ctx, opts) => workerStreamSimple(m, ctx, opts),
		});

		const baseSystem = {
			role: "system" as const,
			content: "You are the observer.",
			timestamp: Date.now(),
			toolsAdded: [
				{
					name: "record_observations",
					description: "Record durable observations",
					parameters: { type: "object", properties: { items: { type: "array" } } },
				},
			],
		};
		const userMsg = {
			role: "user" as const,
			content: "Extract observations from this chunk.",
			timestamp: Date.now(),
		};

		// Turn 1: worker parks a record_observations MCP call and returns toolUse.
		const turn1Stream = streamSimple(model, normalizeContext({ messages: [baseSystem, userMsg] }));
		// Wait a tick for workerDriver.run to set activeWorkerHandle.
		await new Promise((r) => setTimeout(r, 15));
		assert.equal(mainSeen.calls, 0, "Main driver must never run caller-scoped worker calls");
		assert.equal(workerRequests.length, 1);
		assert.equal(workerRequests[0].conversationId, null, "Worker must always start a fresh conversation");
		assert.ok(workerRequests[0].prompt.includes(CALLER_SCOPED_TOOL_NOTE));
		assert.ok(!workerRequests[0].prompt.includes(TOOL_PRIORITY_NOTE));

		const mcpCallPromise = workerRoundTrips.onToolCall(
			"mcp-call-1",
			"record_observations",
			{ items: [{ text: "fact 1" }] },
			new AbortController().signal,
		);

		const turn1Result = await turn1Stream.result();
		assert.equal(turn1Result.stopReason, "toolUse");
		const toolCall = turn1Result.content.find((b) => b.type === "toolCall") as
			| { type: "toolCall"; id: string; name: string; arguments: Record<string, unknown> }
			| undefined;
		assert.ok(toolCall, "Expected toolCall block for record_observations");
		assert.equal(toolCall.name, "record_observations");
		assert.deepEqual(toolCall.arguments, { items: [{ text: "fact 1" }] });
		assert.equal(mainRoundTrips.pendingIds.length, 0, "Main roundTrips must stay untouched");

		// Turn 2: caller executes record_observations locally and returns toolResult.
		const turn2Context = normalizeContext({
			messages: [
				baseSystem,
				userMsg,
				turn1Result,
				{
					role: "toolResult",
					toolCallId: toolCall.id,
					toolName: "record_observations",
					content: [{ type: "text", text: "Recorded 1 new observation." }],
					isError: false,
					timestamp: Date.now(),
				},
			],
		});

		const turn2Stream = streamSimple(model, turn2Context);
		const mcpAck = await mcpCallPromise;
		assert.equal("escalated" in mcpAck, false);
		if (!("escalated" in mcpAck)) {
			assert.equal(mcpAck.content[0].text, "Recorded 1 new observation.");
		}

		// Worker emits final confirmation text and settles the turn.
		pushActivity({ type: "text", delta: "Done recording observations." });
		pushActivity(null);
		activeWorkerHandle = null;
		finishOutcome({
			status: "OK",
			response: "Done recording observations.",
			conversationId: "worker-conv-1",
			finished: true,
			aborted: false,
		});

		const turn2Result = await turn2Stream.result();
		assert.equal(turn2Result.stopReason, "stop");
		const textBlock = turn2Result.content.find((b) => b.type === "text") as { text: string } | undefined;
		assert.equal(textBlock?.text, "Done recording observations.");
		assert.equal(workerRequests.length, 1, "Continuation must re-enter the parked worker handle, not spawn a new turn");
	});

	it("allows native agy 1.5.30 'MCP Tool <name>' permission requests while denying native tools", () => {
		const tools = [{ name: "record_observations" }, { name: "record_reflections" }];
		assert.equal(
			isAllowedCallerScopedPermission({ kind: "execute", title: "MCP Tool record_observations" }, tools),
			true,
		);
		assert.equal(
			isAllowedCallerScopedPermission({ name: "mcp_pi-bridge_record_reflections" }, tools),
			true,
		);
		assert.equal(
			isAllowedCallerScopedPermission({ title: "Run mcp_pi-bridge_record_observations" }, tools),
			true,
		);
		assert.equal(
			isAllowedCallerScopedPermission({ _meta: { mcp: { server: "pi-bridge", tool: "record_observations" } } }, tools),
			true,
		);
		assert.equal(
			isAllowedCallerScopedPermission({ kind: "execute", title: "MCP Tool drop_observations" }, tools),
			false,
		);
		assert.equal(
			isAllowedCallerScopedPermission({ kind: "execute", name: "run_command", title: "Run ls" }, tools),
			false,
		);
	});

	it("routes tool-less ephemeral side calls (cacheRetention: 'none') to ephemeralWorkerStreamSimple without touching main driver", async () => {
		const plainContext = normalizeContext({
			messages: [{ role: "user", content: "Summarize this tool call in 10 words.", timestamp: Date.now() }],
		});
		assert.equal(isEphemeralSideCall(plainContext, { cacheRetention: "none" }), true);
		assert.equal(isEphemeralSideCall(plainContext, undefined), false);
		assert.equal(
			isEphemeralSideCall(
				normalizeContext({
					messages: [
						{
							role: "system",
							content: "sys",
							timestamp: Date.now(),
							toolsAdded: [{ name: "read", description: "read", parameters: { type: "object", properties: {} } }],
						},
						{ role: "user", content: "hi", timestamp: Date.now() },
					],
				}),
				{ cacheRetention: "none" },
			),
			false,
		);

		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ephemeral-worker-"));
		const store = new SessionStore(path.join(tmpDir, "sessions.json"));
		const mainSeen = { calls: 0 };
		const workerRequests: DriverTurnRequest[] = [];
		const mainDriver = {
			activeHandle: { id: "main-active" },
			run() {
				mainSeen.calls++;
				throw new Error("Main driver must not be called for ephemeral side calls");
			},
			async close() {},
		};
		const workerDriver = {
			get activeHandle() {
				return null;
			},
			async run(req: DriverTurnRequest) {
				workerRequests.push(req);
				let emitted = false;
				return {
					id: "ephemeral-worker-1",
					outcome: Promise.resolve({
						status: "OK" as const,
						response: "Checking sync adapter",
						conversationId: "ephemeral-conv-1",
						finished: true,
						aborted: false,
					}),
					next: async (): Promise<DriverActivity | null> => {
						if (emitted) return null;
						emitted = true;
						return { type: "text", delta: "Checking sync adapter" };
					},
					pushExternal: () => {},
				};
			},
			async close() {},
		} as unknown as TurnDriver;
		const workerRoundTrips = new ToolRoundTrips(workerDriver, undefined, { escalateAfterMs: 0 });
		const workerStreamSimple = createStreamSimple({
			entries: [],
			store,
			acpDriver: workerDriver,
			roundTrips: workerRoundTrips,
			engine: "acp",
			callerScopedWorker: true,
		});
		const streamSimple = createStreamSimple({
			entries: [],
			store,
			acpDriver: mainDriver as any,
			roundTrips: new ToolRoundTrips(mainDriver as any),
			engine: "acp",
			ephemeralWorkerStreamSimple: (m, ctx, opts) => workerStreamSimple(m, ctx, opts),
		});

		const result = await streamSimple(model, plainContext, { cacheRetention: "none" }).result();
		assert.equal(mainSeen.calls, 0);
		assert.equal(workerRequests.length, 1);
		assert.equal(result.stopReason, "stop");
		const textBlock = result.content.find((b) => b.type === "text") as { text: string } | undefined;
		assert.equal(textBlock?.text, "Checking sync adapter");
	});

	it("runs an advisor side session on the worker lane with the long transcript, and refuses rather than queue without one", async () => {
		const live = "01a2b127-aabb-7136-93a7-d321b2d6d1b4";
		const isDerivedSession = (id: string | undefined) => isDerivedSessionId(id, live);
		const early = "EARLY-DECISION";
		const context = normalizeContext({
			systemPrompt: "You are the advisor.",
			messages: [
				{ role: "user", content: early, timestamp: 1 },
				{ role: "user", content: "x".repeat(100_000), timestamp: 2 },
				{
					role: "assistant",
					content: [{ type: "text", text: "Here is my plan." }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
					stopReason: "stop",
					timestamp: 3,
				},
				{ role: "user", content: "Advise.", timestamp: 4 },
			],
		});
		const seen = { calls: 0 };
		const parked = fakeDriver(seen) as unknown as TurnDriver;
		const requests: DriverTurnRequest[] = [];
		let sent = false;
		const workerDriver = {
			activeHandle: null,
			async run(req: DriverTurnRequest) {
				requests.push(req);
				return {
					id: "advisor-1",
					outcome: Promise.resolve({ status: "OK" as const, response: "ok", conversationId: "c", finished: true, aborted: false }),
					next: async (): Promise<DriverActivity | null> => {
						if (sent) return null;
						sent = true;
						return { type: "text", delta: "ok" };
					},
					pushExternal: () => {},
				};
			},
		} as unknown as TurnDriver;
		const store = new SessionStore(tmpStorePath());
		const worker = createStreamSimple({
			entries: [], store, acpDriver: workerDriver, roundTrips: new ToolRoundTrips(workerDriver),
			engine: "acp", callerScopedWorker: true, isDerivedSession,
		});
		const main = { entries: [], store, acpDriver: parked, roundTrips: new ToolRoundTrips(parked), engine: "acp" as const, isDerivedSession };
		const options = { sessionId: `advisor-${live}` };

		const ok = await createStreamSimple({ ...main, ephemeralWorkerStreamSimple: worker })(model, context, options).result();
		assert.equal(ok.stopReason, "stop");
		assert.equal(requests.length, 1);
		assert.ok(requests[0].contextBlock?.text.includes(early), "advisor must see the start of the transcript");
		assert.ok(requests[0].prompt.includes(NO_TOOLS_WORKER_NOTE), "zero-tool worker calls must get NO_TOOLS_WORKER_NOTE");
		assert.ok(!requests[0].prompt.includes(CALLER_SCOPED_TOOL_NOTE));

		const refused = await createStreamSimple(main)(model, context, options).result();
		assert.equal(refused.stopReason, "error");
		assert.match(refused.errorMessage ?? "", /worker lane/);
		assert.equal(seen.calls, 0);
	});
});
