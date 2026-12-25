import { EMPTY_ACTOR_TTL_MS, MAX_EMPTY_SESSION_ACTORS, forceNextRunAgentKeys, sessionActors } from "./state.mjs";

function sessionActorCountForTests() {
  return sessionActors.size;
}

function resetSessionActorsForTests() {
  sessionActors.clear();
  forceNextRunAgentKeys.clear();
}

function sessionActor(cacheKey) {
  pruneSessionActors();
  const actor = sessionActors.get(cacheKey);
  if (actor) {
    actor.touchedAt = Date.now();
    return actor;
  }
  const created = {
    cacheKey,
    agentEntry: null,
    activeRun: null,
    subscriber: null,
    inbox: [],
    steeringTurns: new Map(),
    transition: Promise.resolve(),
    pendingTransitions: 0,
    generation: 0,
    touchedAt: Date.now()
  };
  sessionActors.set(cacheKey, created);
  if (sessionActors.size > MAX_EMPTY_SESSION_ACTORS) {
    evictExcessIdleActors();
  }
  return created;
}

function actorIsIdle(actor) {
  return !actor.agentEntry && !actor.activeRun && !actor.subscriber && !actor.pendingTransitions;
}

function dropActor(key) {
  sessionActors.delete(key);
  forceNextRunAgentKeys.delete(key);
}

function pruneSessionActors(now = Date.now()) {
  for (const [key, actor] of sessionActors) {
    if (actorIsIdle(actor) && now - actor.touchedAt >= EMPTY_ACTOR_TTL_MS) {
      dropActor(key);
    }
  }
}

function evictExcessIdleActors() {
  const idleActors = [...sessionActors.entries()]
    .filter(([, actor]) => actorIsIdle(actor))
    .sort((a, b) => a[1].touchedAt - b[1].touchedAt);
  const excess = idleActors.length - MAX_EMPTY_SESSION_ACTORS;
  for (let index = 0; index < excess; index += 1) {
    dropActor(idleActors[index][0]);
  }
}

function withSessionActorTransition(actor, work) {
  actor.pendingTransitions += 1;
  const operation = actor.transition.catch(() => undefined).then(work);
  const settled = operation.finally(() => {
    actor.pendingTransitions = Math.max(0, actor.pendingTransitions - 1);
  });
  actor.transition = settled.then(() => undefined, () => undefined);
  return settled;
}


async function disposeAgentHandle(agent) {
  const dispose = agent?.[Symbol.asyncDispose];
  if (typeof dispose === "function") {
    await dispose.call(agent);
    return;
  }
  agent?.close();
}


function actorOwnsPendingRun(pending) {
  return sessionActors.get(pending.cacheKey) === pending.actor
    && pending.actor.activeRun === pending
    && pending.actor.generation === pending.generation;
}

function actorOwnsAgentGeneration(pending) {
  return sessionActors.get(pending.cacheKey) === pending.actor
    && pending.actor.agentEntry?.agent === pending.agent
    && pending.actor.generation === pending.generation;
}

export {
  actorIsIdle,
  actorOwnsAgentGeneration,
  actorOwnsPendingRun,
  disposeAgentHandle,
  dropActor,
  pruneSessionActors,
  resetSessionActorsForTests,
  sessionActor,
  sessionActorCountForTests,
  withSessionActorTransition,
};
