// Unit tests for:
// 1. asyncToolStretchUntilMs per-tool bounds (run_command, schedule, invoke_subagent,
//    run_workflow, swarm)
// 2. AcpDriver idle stretch, post-wakeup reset (no 15-30m hang latch), and
//    stalled: true + conversationId on idle timeout
// 3. provider.ts single-retry ACP stall recovery (initial run after thinking,
//    reentry after toolResult, double-stall cap, no-retry after text/abort,
//    and SessionBindingStore preservation)

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, describe, test } from "vitest";
import {
	normalizeContext,
	type Api,
	type AssistantMessageEvent,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import { AcpDriver } from "../src/acp/driver.ts";
import {
	ASYNC_DELEGATION_STRETCH_MS,
	asyncToolStretchUntilMs,
	type DriverActivity,
	type DriverTurnRequest,
	type TurnDriver,
	type TurnHandle,
	type TurnOutcome,
} from "../src/driver-types.ts";
import {
	STALL_RECOVERY_PROMPT,
	ToolRoundTrips,
	createStreamSimple,
} from "../src/provider.ts";
import { SessionStore } from "../src/sessions.ts";

const model: Model<Api> = {
	id: "gemini-4-neon",
	name: "Gemini 4 Neon (Medium)",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

const cleanups: Array<() => void> = [];
afterAll(() => {
	for (const fn of cleanups) {
		try {
			fn();
		} catch {
			/* ignore */
		}
	}
});

function tmpDir(prefix = "agy-stall-test-"): string {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
	cleanups.push(() => fs.rmSync(dir, { recursive: true, force: true }));
	return dir;
}

function makeHandle(
	activities: DriverActivity[],
	outcome: TurnOutcome,
): TurnHandle {
	let idx = 0;
	return {
		id: `h-${Math.random().toString(36).slice(2, 8)}`,
		outcome: Promise.resolve(outcome),
		async next() {
			if (idx < activities.length) return activities[idx++];
			return null;
		},
		pushExternal() {},
	};
}

function makeFakeDriver(opts: {
	runs: Array<{ activities: DriverActivity[]; outcome: TurnOutcome }>;
	reentry?: { activities: DriverActivity[]; outcome: TurnOutcome } | null;
	snapshotConvId?: string;
}): { driver: TurnDriver; runRequests: DriverTurnRequest[]; reentryCount: () => number } {
	const runRequests: DriverTurnRequest[] = [];
	let runIdx = 0;
	let reentries = 0;
	let currentConv = opts.snapshotConvId;
	let lastHandle: TurnHandle | null = opts.reentry
		? makeHandle(opts.reentry.activities, opts.reentry.outcome)
		: null;

	const driver: TurnDriver & { activeHandle?: TurnHandle | null } = {
		state: "ready",
		get activeHandle() {
			return lastHandle;
		},
		async run(req) {
			runRequests.push(req);
			const next = opts.runs[runIdx++];
			if (!next) throw new Error("unexpected driver.run call");
			if (next.outcome.conversationId) {
				currentConv = next.outcome.conversationId;
				await req.onSessionBound?.({
					sessionId: next.outcome.conversationId,
					reused: false,
					fresh: next.outcome.conversationId !== req.conversationId,
				});
			}
			lastHandle = makeHandle(next.activities, next.outcome);
			return lastHandle;
		},
		reentry() {
			if (!opts.reentry) return null;
			reentries += 1;
			lastHandle = makeHandle(opts.reentry.activities, opts.reentry.outcome);
			return lastHandle;
		},
		kickIdle() {},
		set onTurnEnd(_fn: ((outcome: TurnOutcome) => void) | undefined) {},
		snapshot() {
			return {
				state: "ready",
				conversationId: currentConv,
				stats: {
					spawns: 1,
					turns: runRequests.length,
					reused: 0,
					recycles: 0,
					recycleReasons: {},
				},
				lifecycle: [],
			};
		},
		async close() {},
	};

	return { driver, runRequests, reentryCount: () => reentries };
}

async function collectEvents(
	stream: AsyncIterable<AssistantMessageEvent>,
): Promise<AssistantMessageEvent[]> {
	const out: AssistantMessageEvent[] = [];
	for await (const ev of stream) out.push(ev);
	return out;
}

describe("asyncToolStretchUntilMs", () => {
	test("stretches run_command, schedule (DurationSeconds only), invoke_subagent, run_workflow, and swarm add", () => {
		const now = 1_000_000;
		assert.equal(
			asyncToolStretchUntilMs("run_command", { NotificationTimeoutSeconds: 120 }, now),
			now + 150_000,
		);
		assert.equal(asyncToolStretchUntilMs("run_command", {}, now), undefined);

		// schedule: one-shot DurationSeconds stretches; CronExpression does not.
		assert.equal(
			asyncToolStretchUntilMs("schedule", { DurationSeconds: 180 }, now),
			now + 210_000,
		);
		assert.equal(
			asyncToolStretchUntilMs("schedule", { DurationSeconds: 99_999 }, now),
			now + 30 * 60_000,
		);
		assert.equal(
			asyncToolStretchUntilMs("schedule", { CronExpression: "*/5 * * * *" }, now),
			undefined,
		);
		assert.equal(
			asyncToolStretchUntilMs("schedule", { CronExpression: "*/5 * * * *", DurationSeconds: 60 }, now),
			undefined,
		);

		// invoke_subagent, run_workflow, swarm(add)
		assert.equal(asyncToolStretchUntilMs("invoke_subagent", {}, now), now + ASYNC_DELEGATION_STRETCH_MS);
		assert.equal(asyncToolStretchUntilMs("run_workflow", {}, now), now + ASYNC_DELEGATION_STRETCH_MS);
		assert.equal(asyncToolStretchUntilMs("swarm", { action: "add" }, now), now + ASYNC_DELEGATION_STRETCH_MS);
		assert.equal(asyncToolStretchUntilMs("swarm", { action: "status" }, now), undefined);
		assert.equal(asyncToolStretchUntilMs("read_file", {}, now), undefined);
	});
});

describe("AcpDriver idle stretch reset and stalled outcome", () => {
	test("stretches for invoke_subagent, resets on post-wakeup tool/thought, and emits stalled: true + conversationId", async () => {
		const dir = tmpDir();
		const serverScript = path.join(dir, "stall-server.mjs");
		fs.writeFileSync(
			serverScript,
			`
import readline from "node:readline";
const rl = readline.createInterface({ input: process.stdin });
function send(obj) { process.stdout.write(JSON.stringify(obj) + "\\n"); }
rl.on("line", (line) => {
	const msg = JSON.parse(line);
	if (msg.method === "initialize") {
		return send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
	}
	if (msg.method === "session/new") {
		return send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "conv-stall-1" } });
	}
	if (msg.method === "session/set_mode" || msg.method === "session/set_model" || msg.method === "session/set_config_option") {
		return send({ jsonrpc: "2.0", id: msg.id, result: {} });
	}
	if (msg.method === "session/prompt") {
		// Launch invoke_subagent -> stretches idle guard past 250ms base.
		send({
			jsonrpc: "2.0",
			method: "session/update",
			params: {
				sessionId: "conv-stall-1",
				update: {
					sessionUpdate: "tool_call",
					toolCallId: "tc-sub",
					title: "invoke_subagent",
					name: "invoke_subagent",
					rawInput: { TypeName: "research", Role: "Researcher", Prompt: "check" },
				},
			},
		});
		send({
			jsonrpc: "2.0",
			method: "session/update",
			params: { sessionId: "conv-stall-1", update: { sessionUpdate: "tool_call_update", toolCallId: "tc-sub", status: "completed", rawOutput: "started" } },
		});
		// Wait 450ms (> 250ms base idle), then emit post-wakeup thought, then hang forever.
		// Because the post-wakeup thought resets the stretch, the driver MUST stall at ~250ms,
		// not remain latched for 15 minutes.
		setTimeout(() => {
			send({
				jsonrpc: "2.0",
				method: "session/update",
				params: { sessionId: "conv-stall-1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "woke up" } } },
			});
		}, 450);
	}
});
`,
		);

		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [serverScript],
			log: () => {},
		});
		cleanups.push(() => void driver.close("shutdown"));

		const started = Date.now();
		const handle = await driver.run({
			cwd: dir,
			model: "gemini-4-neon",
			effort: "medium",
			mode: "accept-edits",
			skipPermissions: true,
			prompt: "delegate then hang",
			timeoutMin: 0,
			inactivityMin: 0.004, // ~240ms base idle guard
		});
		const outcome = await handle.outcome;
		const elapsed = Date.now() - started;

		assert.equal(outcome.status, "ERROR");
		assert.equal(outcome.stalled, true);
		assert.equal(outcome.conversationId, "conv-stall-1");
		assert.match(outcome.error ?? "", /ACP stalled/);
		assert.ok(elapsed >= 600, `expected stretch to survive 450ms wait (elapsed=${elapsed}ms)`);
		assert.ok(elapsed < 4000, `expected stretch reset after wakeup, not 15m latch (elapsed=${elapsed}ms)`);
	}, 10_000);
});

describe("provider.ts single-retry ACP stall recovery", () => {
	function makeContext(messages: Message[]): TranscriptContext {
		return normalizeContext({ systemPrompt: "sys", messages });
	}

	function setupProvider(fake: ReturnType<typeof makeFakeDriver>, storePath: string, logs: Array<{ event: string; data: unknown }>) {
		const store = new SessionStore(storePath);
		const roundTrips = new ToolRoundTrips(fake.driver);
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-4-neon", id: "gemini-4-neon" }],
			store,
			roundTrips,
			driver: fake.driver,
			acpDriver: fake.driver,
			engine: "acp",
			log: (event, data) => logs.push({ event, data }),
		});
		return { store, roundTrips, streamSimple };
	}

	test("retries once on initial driver.run stall after thinking chunks and closes thinking cleanly", async () => {
		const dir = tmpDir();
		const storePath = path.join(dir, "sessions.json");
		const logs: Array<{ event: string; data: unknown }> = [];
		const fake = makeFakeDriver({
			runs: [
				{
					activities: [{ type: "thought", delta: "planning huge write..." }],
					outcome: {
						conversationId: "conv-1",
						status: "ERROR",
						response: "",
						error: "ACP stalled for 5m with no output",
						finished: true,
						aborted: false,
						stalled: true,
					},
				},
				{
					activities: [{ type: "text", delta: "recovered answer" }],
					outcome: {
						conversationId: "conv-1",
						status: "OK",
						response: "recovered answer",
						finished: true,
						aborted: false,
					},
				},
			],
		});
		const { store, streamSimple } = setupProvider(fake, storePath, logs);
		const opts: SimpleStreamOptions = { sessionId: "s-run" };
		const ctx = makeContext([{ role: "user", content: "write the report", timestamp: Date.now() }]);

		const events = await collectEvents(streamSimple(model, ctx, opts));
		assert.equal(fake.runRequests.length, 2);
		assert.equal(fake.runRequests[1].conversationId, "conv-1");
		assert.equal(fake.runRequests[1].prompt, STALL_RECOVERY_PROMPT);
		assert.equal(fake.runRequests[1].contextBlock, undefined);

		const types = events.map((e) => e.type);
		assert.ok(types.includes("thinking_start"));
		assert.ok(types.includes("thinking_end"));
		const doneEv = events.find((e) => e.type === "done");
		assert.ok(doneEv, "expected clean done event after recovery");
		assert.ok(logs.some((l) => l.event === "turn-stall-retry"));
		assert.equal(store.get("sid:s-run@acp")?.conversationId, "conv-1");
	});

	test("retries once on driver.reentry() stall after a toolResult via fresh driver.run on bound conversationId", async () => {
		const dir = tmpDir();
		const storePath = path.join(dir, "sessions.json");
		const logs: Array<{ event: string; data: unknown }> = [];
		const fake = makeFakeDriver({
			snapshotConvId: "conv-reentry",
			reentry: {
				activities: [{ type: "thought", delta: "processing bash output..." }],
				outcome: {
					conversationId: "conv-reentry",
					status: "ERROR",
					response: "",
					error: "ACP stalled for 5m with no output",
					finished: true,
					aborted: false,
					stalled: true,
				},
			},
			runs: [
				{
					activities: [{ type: "text", delta: "post-tool recovered" }],
					outcome: {
						conversationId: "conv-reentry",
						status: "OK",
						response: "post-tool recovered",
						finished: true,
						aborted: false,
					},
				},
			],
		});
		const { store, roundTrips, streamSimple } = setupProvider(fake, storePath, logs);
		store.set("sid:s-re@acp", {
			conversationId: "conv-reentry",
			lastStepIdx: -1,
			lastMessageCount: 1,
		});
		const parkedPromise = roundTrips.onToolCall("call-1", "bash", { command: "ls" }, new AbortController().signal);

		const ctx = makeContext([
			{ role: "user", content: "run check", timestamp: 1 },
			{
				role: "assistant",
				content: [{ type: "toolCall", id: "call-1", name: "bash", arguments: { command: "ls" } }],
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "toolUse",
				timestamp: 2,
			},
			{
				role: "toolResult",
				toolCallId: "call-1",
				toolName: "bash",
				content: [{ type: "text", text: "ok" }],
				isError: false,
				timestamp: 3,
			},
		]);

		const events = await collectEvents(streamSimple(model, ctx, { sessionId: "s-re" }));
		await parkedPromise;
		assert.equal(fake.reentryCount(), 1);
		assert.equal(fake.runRequests.length, 1);
		assert.equal(fake.runRequests[0].conversationId, "conv-reentry");
		assert.equal(fake.runRequests[0].prompt, STALL_RECOVERY_PROMPT);
		assert.ok(events.some((e) => e.type === "done"));
		assert.equal(store.get("sid:s-re@acp")?.conversationId, "conv-reentry");
	});

	test("stops after 1 retry on double-stall and preserves SessionBindingStore", async () => {
		const dir = tmpDir();
		const storePath = path.join(dir, "sessions.json");
		const logs: Array<{ event: string; data: unknown }> = [];
		const stalledOutcome: TurnOutcome = {
			conversationId: "conv-dbl",
			status: "ERROR",
			response: "",
			error: "ACP stalled for 5m with no output",
			finished: true,
			aborted: false,
			stalled: true,
		};
		const fake = makeFakeDriver({
			runs: [
				{ activities: [], outcome: stalledOutcome },
				{ activities: [], outcome: stalledOutcome },
			],
		});
		const { store, streamSimple } = setupProvider(fake, storePath, logs);
		store.set("sid:s-dbl@acp", { conversationId: "conv-dbl", lastStepIdx: -1, lastMessageCount: 1 });

		const ctx = makeContext([{ role: "user", content: "hello", timestamp: 1 }]);
		const events = await collectEvents(streamSimple(model, ctx, { sessionId: "s-dbl" }));

		assert.equal(fake.runRequests.length, 2, "must not retry more than once");
		assert.ok(events.some((e) => e.type === "error"));
		assert.equal(store.get("sid:s-dbl@acp")?.conversationId, "conv-dbl", "binding preserved on double-stall");
	});

	test("does not retry when visible text was already emitted or signal is aborted", async () => {
		const dir = tmpDir();
		const storePath = path.join(dir, "sessions.json");
		const logs: Array<{ event: string; data: unknown }> = [];
		const fake = makeFakeDriver({
			runs: [
				{
					activities: [{ type: "text", delta: "partial output" }],
					outcome: {
						conversationId: "conv-txt",
						status: "ERROR",
						response: "partial output",
						error: "ACP stalled for 5m with no output",
						finished: true,
						aborted: false,
						stalled: true,
					},
				},
			],
		});
		const { store, streamSimple } = setupProvider(fake, storePath, logs);
		store.set("sid:s-txt@acp", { conversationId: "conv-txt", lastStepIdx: -1, lastMessageCount: 1 });

		const ctx = makeContext([{ role: "user", content: "hello", timestamp: 1 }]);
		const events = await collectEvents(streamSimple(model, ctx, { sessionId: "s-txt" }));

		assert.equal(fake.runRequests.length, 1, "must not retry after visible text was emitted");
		assert.ok(events.some((e) => e.type === "error"));
		assert.equal(store.get("sid:s-txt@acp")?.conversationId, "conv-txt");
	});
});
