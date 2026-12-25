"use strict";
/* FurGood Allocator demo.
   SYNTHETIC data only (sample-data.json). Two scoring modes, same
   {score, reasons[]} contract:
   - Model mode: optional scorer.json (real v4 export:
     logistic_drop_watchlist_platt_calibrated) evaluated in-browser.
     Public model build ships scorer.json per host Discussion clarification
     772167/772183; no fixture, no competition data download.
   - B1 fallback: transparent heuristic, zero predictive claim.
     Used whenever scorer.json is absent, invalid, synthetic, or its
     validation gate metadata does not pass. The banner always says
     which mode is live. */

const WATCHLIST = ["PhotoAmt", "VideoAmt", "Fee"];
const EXPECTED_NUMERIC = ["Age", "Quantity", "DescriptionChars",
  "HasDescription", "IsMixedBreed", "ColorCount"];
const EXPECTED_CATEGORICAL = ["Type", "Breed1", "Breed2", "Gender",
  "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
  "Vaccinated", "Dewormed", "Sterilized", "Health", "State"];
/* Judgement blend weights (points of 100), shown on screen in model
   mode. Model probability is one input, never the whole rank. */
const BLEND_WEIGHTS = { model: 40, waiting: 25, urgency: 15, gap: 12, incomplete: 8 };
const RESERVE_TOP_N = 5;
const RESERVE_MIN = 2; /* of top 5: Type 2 or age <= 5 months */

const state = { animals: [], order: [], audit: [], scorer: null,
  scorerStatus: "loading", reserveIds: new Set() };
const $ = (typeof document !== "undefined")
  ? (id) => document.getElementById(id) : () => null;
const idr = (n) => "Rp" + Math.round(n).toLocaleString("id-ID");
const gapOf = (a) => Math.max(0, a.fundingGoal - a.fundingRaised);
const esc = (s) => String(s).replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z))));

/* ---------- B1 heuristic (unchanged fallback) ---------- */

function profileCompleteness(a) {
  let s = 0;
  if (a.photoCount >= 4) s += 0.4; else if (a.photoCount >= 2) s += 0.2;
  if (a.descriptionChars >= 400) s += 0.4; else if (a.descriptionChars >= 200) s += 0.2;
  if (a.sterilised) s += 0.1;
  if (a.vaccinated) s += 0.1;
  return Math.min(1, s);
}

function heuristicScore(a) {
  const days = Math.min(40, (a.daysWaiting / 600) * 40);
  const urgency = (a.urgency / 5) * 25;
  const gapShare = a.fundingGoal > 0 ? gapOf(a) / a.fundingGoal : 0;
  const gap = gapShare * 20;
  const incomplete = (1 - profileCompleteness(a)) * 15;
  const score = Math.round((days + urgency + gap + incomplete) * 10) / 10;
  const reasons = [];
  if (a.daysWaiting >= 365) reasons.push(`Waiting ${a.daysWaiting} days (over a year)`);
  else if (a.daysWaiting >= 180) reasons.push(`Waiting ${a.daysWaiting} days`);
  if (a.urgency >= 4) reasons.push(`Staff urgency ${a.urgency}/5: ${a.needLabel}`);
  if (gapShare >= 0.7) reasons.push(`Funding gap ${idr(gapOf(a))} (${Math.round(gapShare * 100)}% of goal)`);
  else if (gapShare >= 0.4) reasons.push(`Funding gap ${idr(gapOf(a))}`);
  if (profileCompleteness(a) < 0.5) reasons.push("Profile incomplete — likely overlooked");
  if (!reasons.length) reasons.push("Lower waiting time and smaller gap");
  return { score, reasons: reasons.slice(0, 3) };
}

/* ---------- v4 scorer contract ---------- */

/* Mirror of notebook _cat_key: numeric codes normalise to int strings,
   empty/NaN-like values become "missing". */
function catKey(value) {
  if (value === null || value === undefined) return "missing";
  if (typeof value === "number" && Number.isNaN(value)) return "missing";
  const text = String(value).trim();
  if (["", "nan", "NaN", "None", "<NA>", "nat"].includes(text)) return "missing";
  const num = Number(text);
  if (Number.isFinite(num) && text !== "") {
    return Number.isInteger(num) ? String(num) : text;
  }
  return text;
}

function profileFromAnimal(a) {
  const desc = typeof a.Description === "string" ? a.Description : "";
  const breed2 = Number(a.Breed2);
  const colors = [a.Color1, a.Color2, a.Color3].map(Number);
  return {
    Type: a.Type, Age: a.Age, Quantity: a.Quantity,
    Breed1: a.Breed1, Breed2: a.Breed2, Gender: a.Gender,
    Color1: a.Color1, Color2: a.Color2, Color3: a.Color3,
    MaturitySize: a.MaturitySize, FurLength: a.FurLength,
    Vaccinated: a.Vaccinated, Dewormed: a.Dewormed,
    Sterilized: a.Sterilized, Health: a.Health, State: a.State,
    DescriptionChars: desc ? desc.length : a.descriptionChars,
    HasDescription: desc.trim().length > 0 ? 1 : 0,
    IsMixedBreed: Number.isFinite(breed2) && breed2 !== 0 ? 1 : 0,
    ColorCount: colors.filter((c) => Number.isFinite(c) && c !== 0).length,
  };
}

/* Gate metadata is re-derived from scorer.validation (the export has
   no ship_gate block; parity was verified in the notebook, = 0).
   Any missing/failing check => not a shippable scorer => B1. */
function validateScorer(spec, opts = {}) {
  const errors = [];
  if (!spec || typeof spec !== "object") return { ok: false, errors: ["not an object"] };
  if (spec._synthetic_fixture && !opts.allowSyntheticFixture) {
    errors.push("synthetic fixture, not the real scorer");
  }
  if (spec.model_type !== "logistic_drop_watchlist_platt_calibrated") {
    errors.push("model_type is not logistic_drop_watchlist_platt_calibrated");
  }
  if (spec.model_version !== "v4") errors.push("model_version is not v4");
  if (spec.target !== "primary_ge3") errors.push("target is not primary_ge3");
  const cal = spec.calibration || {};
  if (!(Number.isFinite(cal.a) && cal.a > 0)) errors.push("Platt slope a must be finite and > 0");
  if (!Number.isFinite(cal.b)) errors.push("Platt intercept b must be finite");
  const enc = spec.encoder || {};
  const numeric = enc.numeric || {};
  const categorical = enc.categorical || {};
  for (const f of EXPECTED_NUMERIC) {
    const s = numeric[f];
    if (!s || !Number.isFinite(s.median) || !Number.isFinite(s.mean)
        || !Number.isFinite(s.scale) || s.scale <= 0) {
      errors.push(`encoder numeric stats missing/invalid: ${f}`);
    }
  }
  for (const f of EXPECTED_CATEGORICAL) {
    if (!categorical[f] || !Array.isArray(categorical[f].categories)) {
      errors.push(`encoder categories missing: ${f}`);
    }
  }
  const names = enc.design_names;
  const coefs = spec.coefficients;
  if (!Array.isArray(names) || !Array.isArray(coefs) || names.length !== coefs.length) {
    errors.push("coefficients/design_names length mismatch");
  } else {
    if (!coefs.every(Number.isFinite)) errors.push("non-finite coefficient");
    for (const w of WATCHLIST) {
      if (names.some((n) => n === w || String(n).startsWith(w + "="))) {
        errors.push(`watchlist feature in scorer: ${w}`);
      }
    }
  }
  if (!Number.isFinite(spec.intercept)) errors.push("intercept not finite");
  const v = spec.validation || {};
  const nested = v.nested_calibration || {};
  const platt = nested.platt_metrics || {};
  const raw = nested.raw_metrics || {};
  const dummy = v.dummy_stratified_oof || {};
  const calib = v.calibration_platt_outer_oof || {};
  const gateChecks = [
    ["PR-AUC gain over dummy >= 0.05",
      Number.isFinite(platt.pr_auc) && Number.isFinite(dummy.pr_auc)
      && platt.pr_auc - dummy.pr_auc >= 0.05],
    ["recall@top20 gain over dummy >= 0.03",
      Number.isFinite(platt.recall_top20) && Number.isFinite(dummy.recall_top20)
      && platt.recall_top20 - dummy.recall_top20 >= 0.03],
    ["calibration max decile gap <= 0.04",
      Number.isFinite(calib.max_abs_gap) && calib.max_abs_gap <= 0.04],
    ["Brier worsening vs uncalibrated <= 0.002",
      Number.isFinite(platt.brier) && Number.isFinite(raw.brier)
      && platt.brier - raw.brier <= 0.002],
  ];
  for (const [label, pass] of gateChecks) {
    if (!pass) errors.push(`gate metadata fail/missing: ${label}`);
  }
  return { ok: errors.length === 0, errors };
}

function scoreWithScorer(spec, animal) {
  const profile = profileFromAnimal(animal);
  const enc = spec.encoder;
  const coefByName = new Map(enc.design_names.map((n, i) => [n, spec.coefficients[i]]));
  const contributions = {};
  let logit = spec.intercept;
  for (const f of Object.keys(enc.numeric)) {
    const s = enc.numeric[f];
    let x = Number(profile[f]);
    if (!Number.isFinite(x)) x = s.median;
    const c = (coefByName.get(f) || 0) * ((x - s.mean) / s.scale);
    contributions[f] = (contributions[f] || 0) + c;
    logit += c;
  }
  for (const f of Object.keys(enc.categorical)) {
    const key = `${f}=${catKey(profile[f])}`;
    const c = coefByName.has(key) ? coefByName.get(key) : 0; /* unseen -> 0 */
    contributions[f] = (contributions[f] || 0) + c;
    logit += c;
  }
  const base = sigmoid(logit);
  const clipped = Math.max(1e-6, Math.min(1 - 1e-6, base));
  const prob = sigmoid(spec.calibration.a * Math.log(clipped / (1 - clipped))
    + spec.calibration.b);
  const labels = spec.friendly_labels || {};
  const reasons = Object.entries(contributions)
    .filter(([, v]) => v !== 0)
    .sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]))
    .slice(0, 3)
    .map(([f, v]) => `${labels[f] || f}: profile pattern linked to `
      + `${v > 0 ? "longer" : "shorter"} waits in starter data `
      + `(${v > 0 ? "+" : ""}${v.toFixed(2)} logit, association not cause)`);
  if (!reasons.length) {
    reasons.push("No strong long-stay profile pattern; rank by waiting time and need");
  }
  return { prob, base, logit, contributions, reasons };
}

/* ---------- priority blend + exposure floor ---------- */

function priorityScore(a, scorer = state.scorer) {
  if (!scorer) {
    const h = heuristicScore(a);
    return { score: h.score, reasons: h.reasons, mode: "B1", modelProb: null,
      components: null };
  }
  const m = scoreWithScorer(scorer, a);
  const gapShare = a.fundingGoal > 0 ? gapOf(a) / a.fundingGoal : 0;
  const parts = {
    model: m.prob,
    waiting: Math.min(1, a.daysWaiting / 600),
    urgency: a.urgency / 5,
    gap: gapShare,
    incomplete: 1 - profileCompleteness(a),
  };
  const components = {};
  let score = 0;
  for (const k of Object.keys(BLEND_WEIGHTS)) {
    components[k] = Math.round(parts[k] * BLEND_WEIGHTS[k] * 10) / 10;
    score += parts[k] * BLEND_WEIGHTS[k];
  }
  const reasons = [...m.reasons];
  if (a.daysWaiting >= 180) reasons.push(`Waiting ${a.daysWaiting} days`);
  if (a.urgency >= 4) reasons.push(`Staff urgency ${a.urgency}/5: ${a.needLabel}`);
  if (gapShare >= 0.4) reasons.push(`Funding gap ${idr(gapOf(a))}`);
  return { score: Math.round(score * 10) / 10, reasons: reasons.slice(0, 4),
    mode: "model", modelProb: m.prob, components };
}

function reserveEligible(a) {
  const ageMonths = Number.isFinite(Number(a.Age)) ? Number(a.Age)
    : (a.ageYears || 0) * 12;
  return Number(a.Type) === 2 || ageMonths <= 5;
}

/* Exposure floor: at least RESERVE_MIN of the top RESERVE_TOP_N slots
   go to Type 2 / age <= 5 months animals when available, by swapping
   in the highest-ranked eligible animal below the window for the
   lowest-ranked non-eligible animal inside it. Promoted ids are
   returned so the UI can mark the reserve reason. Staff override
   afterwards is unrestricted. */
function applyReserveFloor(ordered) {
  const list = [...ordered];
  const promotedIds = [];
  const windowSize = Math.min(RESERVE_TOP_N, list.length);
  const countEligible = () => list.slice(0, windowSize)
    .filter(reserveEligible).length;
  while (countEligible() < Math.min(RESERVE_MIN, windowSize)) {
    const candIdx = list.findIndex((a, i) => i >= windowSize && reserveEligible(a));
    if (candIdx < 0) break;
    let swapIdx = -1;
    for (let i = windowSize - 1; i >= 0; i--) {
      if (!reserveEligible(list[i])) { swapIdx = i; break; }
    }
    if (swapIdx < 0) break;
    [list[swapIdx], list[candIdx]] = [list[candIdx], list[swapIdx]];
    promotedIds.push(list[swapIdx].id);
  }
  return { order: list, promotedIds };
}

function modelOrder(animals, scorer = state.scorer) {
  const sorted = [...animals].sort(
    (x, y) => priorityScore(y, scorer).score - priorityScore(x, scorer).score);
  const { order, promotedIds } = applyReserveFloor(sorted);
  return { ids: order.map((a) => a.id), promotedIds };
}

/* ---------- UI (browser only) ---------- */

function profileHint(a) {
  const hints = [];
  if (a.photoCount < 4) hints.push("add photos");
  if (a.descriptionChars < 400) hints.push("longer description");
  if (!a.vaccinated) hints.push("vaccination status");
  return hints.length ? "Profile hint: " + hints.join(", ") + "." : "";
}

function visibleAnimals() {
  const q = $("q").value.trim().toLowerCase();
  const sp = $("species").value, need = $("need").value;
  const minDays = Number($("minDays").value || 0);
  const byId = new Map(state.animals.map((a) => [a.id, a]));
  let list = state.order.map((id) => byId.get(id)).filter(Boolean);
  list = list.filter((a) =>
    (!q || a.name.toLowerCase().includes(q)) &&
    (!sp || a.species === sp) &&
    (!need || a.needType === need) &&
    a.daysWaiting >= minDays);
  const sort = $("sort").value;
  if (sort === "days") list.sort((x, y) => y.daysWaiting - x.daysWaiting);
  else if (sort === "gap") list.sort((x, y) => gapOf(y) - gapOf(x));
  /* priority sort = current order (model order + floor + overrides) */
  return list;
}

function scorerBanner() {
  if (state.scorer) {
    const v = state.scorer.validation || {};
    const nested = v.nested_calibration || {};
    const platt = nested.platt_metrics || {};
    const calib = v.calibration_platt_outer_oof || {};
    return `Model mode: simpler transparent model — no photo/video/fee inputs — `
      + `Platt-calibrated long-stay proxy (not a prediction for this animal). `
      + `Outer-OOF PR-AUC ${Number.isFinite(platt.pr_auc) ? platt.pr_auc.toFixed(4) : "?"}, recall@top20 ${Number.isFinite(platt.recall_top20) ? platt.recall_top20.toFixed(4) : "?"}, `
      + `calibration max decile gap ${Number.isFinite(calib.max_abs_gap) ? calib.max_abs_gap.toFixed(4) : "?"}. `
      + `Blend weights (judgement, of 100): model ${BLEND_WEIGHTS.model}, `
      + `waiting ${BLEND_WEIGHTS.waiting}, urgency ${BLEND_WEIGHTS.urgency}, `
      + `funding gap ${BLEND_WEIGHTS.gap}, profile incompleteness ${BLEND_WEIGHTS.incomplete}.`;
  }
  return `B1 heuristic fallback — ${state.scorerStatus}. Score is a transparent `
    + `heuristic (waiting 40 + urgency 25 + funding gap 20 + profile `
    + `incompleteness 15), zero predictive claim. `
    + `Model evidence and deployment are explained in the attached Kaggle notebook and writeup.`;
}

function render() {
  $("scorerStatus").textContent = scorerBanner();
  const list = visibleAnimals();
  $("status").textContent = list.length
    ? `${list.length} synthetic animals shown. Rank = priority order `
      + `(exposure floor + staff overrides applied; floor is set on the full board before filters).`
    : "No animals match these filters.";
  $("cards").innerHTML = list.map((a, i) => {
    const p = priorityScore(a);
    const pct = a.fundingGoal ? Math.round((a.fundingRaised / a.fundingGoal) * 100) : 0;
    const reserve = state.reserveIds.has(a.id)
      ? `<li class="reserve">Exposure-floor reserve (Type 2 / age ≤5 mo rotation slot — staff can override)</li>` : "";
    const breakdown = p.components
      ? `<p class="meta">Blend: model ${p.components.model} + waiting ${p.components.waiting} `
        + `+ urgency ${p.components.urgency} + gap ${p.components.gap} `
        + `+ incomplete ${p.components.incomplete} · model proxy `
        + `${Math.round(p.modelProb * 100)}% (Platt-calibrated long-stay proxy)</p>` : "";
    return `<li class="card${i === 0 ? " top" : ""}">
      <div class="rank">#${i + 1} priority</div>
      <h3>${esc(a.name)} <small>(${esc(a.species)}, ${a.ageYears}y, ${esc(a.size)})</small></h3>
      <p class="meta">${esc(a.needLabel)} · waiting ${a.daysWaiting} days · urgency ${a.urgency}/5</p>
      <div class="score">${p.score}<small> / 100 ${p.mode === "model" ? "blend score" : "heuristic score (B1)"}</small></div>
      ${breakdown}
      <div class="bar" aria-label="Funding ${pct}% of goal"><i style="width:${pct}%"></i></div>
      <p class="meta">Raised ${idr(a.fundingRaised)} of ${idr(a.fundingGoal)} · gap ${idr(gapOf(a))}</p>
      <ul class="chips">${reserve}${p.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      ${profileHint(a) ? `<p class="hint">${esc(profileHint(a))}</p>` : ""}
      <div class="actions">
        <button type="button" class="secondary" data-move="-1" data-id="${a.id}" aria-label="Move ${esc(a.name)} up (staff override)">↑ Pin up</button>
        <button type="button" class="secondary" data-move="1" data-id="${a.id}" aria-label="Move ${esc(a.name)} down (staff override)">↓ Move down</button>
      </div>
    </li>`;
  }).join("");
}

function logAudit(text) {
  state.audit.push(`${new Date().toLocaleTimeString()} — ${text}`);
  $("audit").innerHTML = state.audit.map((x) => `<li>${esc(x)}</li>`).join("");
}

function resetToModelOrder(logIt) {
  const { ids, promotedIds } = modelOrder(state.animals);
  state.order = ids;
  state.reserveIds = new Set(promotedIds);
  if (promotedIds.length) {
    const names = promotedIds.map(
      (id) => (state.animals.find((a) => a.id === id) || {}).name || id);
    logAudit(`Exposure floor: ${names.join(", ")} reserved into top ${RESERVE_TOP_N} `
      + `(Type 2 / age ≤5 mo rotation; staff can override).`);
  }
  if (logIt) logAudit(`Staff reset board to ${state.scorer ? "model blend" : "B1 heuristic"} order.`);
}

function move(id, delta) {
  const i = state.order.indexOf(id);
  const j = i + delta;
  if (i < 0 || j < 0 || j >= state.order.length) return;
  [state.order[i], state.order[j]] = [state.order[j], state.order[i]];
  const a = state.animals.find((x) => x.id === id);
  logAudit(`Staff override: ${a.name} moved ${delta < 0 ? "up" : "down"} to position ${j + 1}.`);
  render();
}

function allocate() {
  const pool = Number($("pool").value || 0);
  const list = visibleAnimals().filter((a) => gapOf(a) > 0);
  if (pool <= 0 || !list.length) {
    $("allocOut").innerHTML = "<p>Enter a pool above zero with at least one visible funding gap.</p>";
    return;
  }
  /* Weight = priority score x gap share; cap each at its gap; one
     redistribution pass for capped leftover. Simulation only. */
  let remaining = pool;
  const amounts = new Map(list.map((a) => [a.id, 0]));
  for (let pass = 0; pass < 3 && remaining > 0; pass++) {
    const open = list.filter((a) => amounts.get(a.id) < gapOf(a));
    if (!open.length) break;
    const weights = open.map((a) => priorityScore(a).score * (gapOf(a) / a.fundingGoal));
    const totalW = weights.reduce((s, w) => s + w, 0) || 1;
    let spent = 0;
    open.forEach((a, i) => {
      const want = (remaining * weights[i]) / totalW;
      const give = Math.min(want, gapOf(a) - amounts.get(a.id));
      amounts.set(a.id, amounts.get(a.id) + give);
      spent += give;
    });
    remaining -= spent;
    if (spent <= 0) break;
  }
  const rows = list.filter((a) => amounts.get(a.id) > 0)
    .map((a) => `<tr><td>${esc(a.name)}</td><td>${esc(a.needLabel)}</td><td>${idr(amounts.get(a.id))}</td></tr>`).join("");
  $("allocOut").innerHTML =
    `<table class="alloc"><thead><tr><th>Animal</th><th>Need</th><th>Simulated allocation</th></tr></thead><tbody>${rows}</tbody></table>
     <p>Pool ${idr(pool)} · allocated ${idr(pool - remaining)} · leftover ${idr(remaining)} (all visible gaps capped or pool exhausted). Simulation only — no payment is taken.</p>`;
}

async function loadScorer() {
  try {
    const res = await fetch("scorer.json");
    if (!res.ok) {
      state.scorerStatus = `scorer.json not present (HTTP ${res.status}); `
        + `scorer.json could not be loaded from this hosting folder`;
      return;
    }
    const spec = await res.json();
    const verdict = validateScorer(spec);
    if (!verdict.ok) {
      state.scorerStatus = `scorer.json rejected (${verdict.errors.join("; ")})`;
      return;
    }
    state.scorer = spec;
    state.scorerStatus = "scorer.json loaded and gate metadata verified";
  } catch (err) {
    state.scorerStatus = `scorer.json could not be loaded (${err.message})`;
  }
}

async function init() {
  try {
    const res = await fetch("sample-data.json");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    state.animals = data.animals;
    await loadScorer();
    resetToModelOrder(false);
    render();
  } catch (err) {
    $("status").textContent =
      "Could not load sample-data.json (" + err.message + "). Serve this folder over HTTP, e.g. run: python3 -m http.server 8000  — then open http://localhost:8000/";
  }
}

if (typeof document !== "undefined") {
  ["q", "species", "need", "minDays", "sort"].forEach((id) =>
    $(id).addEventListener("input", render));
  $("cards").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-move]");
    if (btn) move(btn.dataset.id, Number(btn.dataset.move));
  });
  $("resetOrder").addEventListener("click", () => {
    resetToModelOrder(true);
    render();
  });
  $("allocate").addEventListener("click", allocate);
  $("copySummary").addEventListener("click", async () => {
    const top = visibleAnimals().slice(0, 5);
    const mode = state.scorer
      ? "simpler transparent model, no photo/video/fee inputs, Platt-calibrated long-stay proxy"
      : "B1 heuristic, zero predictive claim";
    const text = `Shelter priority summary (SYNTHETIC DEMO; ${mode})\n`
      + top.map((a, i) => {
        const p = priorityScore(a);
        const reserve = state.reserveIds.has(a.id) ? " [exposure-floor reserve]" : "";
        return `${i + 1}. ${a.name} (${a.species})${reserve} — ${a.needLabel}; `
          + `gap ${idr(gapOf(a))}; waiting ${a.daysWaiting} days. Why: ${p.reasons.join("; ")}`;
      }).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      $("copyMsg").textContent = "Copied.";
    } catch {
      $("copyMsg").textContent = "Clipboard unavailable in this browser context.";
    }
  });
  init();
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { BLEND_WEIGHTS, RESERVE_TOP_N, RESERVE_MIN, catKey,
    profileFromAnimal, validateScorer, scoreWithScorer, heuristicScore,
    priorityScore, reserveEligible, applyReserveFloor, modelOrder,
    profileCompleteness };
}
