

const sessionActors = new Map();
const MAX_EMPTY_SESSION_ACTORS = 128;
const EMPTY_ACTOR_TTL_MS = 30 * 60 * 1000;
const retiredToolCalls = new Map();
const recentRunTerminations = [];
const runtimeStartedAt = new Date().toISOString();
const runtimeCounters = { leaseExpired: 0, cancelled: 0, authenticationFailures: 0, cleanupFailures: 0 };
const trajectorySessionStates = new Map();
const maxTrajectorySessionStates = 4096;
const activeClientToolCaptures = new Map();
const agentRequestLifecycles = new Map();
const maxAgentRequestLifecycles = 4096;
const pendingAgentOutputOwner = Symbol("pendingAgentOutputOwner");
const forceNextRunAgentKeys = new Set();
const tracedTrajectoryInputContentIds = new Set();

export {
  EMPTY_ACTOR_TTL_MS,
  MAX_EMPTY_SESSION_ACTORS,
  activeClientToolCaptures,
  agentRequestLifecycles,
  forceNextRunAgentKeys,
  maxAgentRequestLifecycles,
  maxTrajectorySessionStates,
  pendingAgentOutputOwner,
  recentRunTerminations,
  retiredToolCalls,
  runtimeCounters,
  runtimeStartedAt,
  sessionActors,
  tracedTrajectoryInputContentIds,
  trajectorySessionStates,
};
