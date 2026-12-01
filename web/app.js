const badge = document.querySelector("#modeBadge");
const loadBtn = document.querySelector("#loadBtn");
const startBtn = document.querySelector("#startBtn");
const stopBtn = document.querySelector("#stopBtn");
const resetBtn = document.querySelector("#resetBtn");
const replayBtn = document.querySelector("#replayBtn");
const liveBtn = document.querySelector("#liveBtn");
const initSelect = document.querySelector("#initSelect");
const errorBox = document.querySelector("#error");
const video = document.querySelector("#mainView");
const still = document.querySelector("#mainStill");
const stages = document.querySelector("#stages");
const owner = document.querySelector("#owner");
const result = document.querySelector("#result");
const timing = document.querySelector("#timing");
const detail = document.querySelector("#detail");
const wrist = document.querySelector("#wristView");

let uiMode = null;
let phase = "idle";
let poll = null;
let lastSeq = -1;

function setBadge(mode, lost) {
  badge.className = "badge " + (lost ? "lost" : mode === "live" ? "live" : mode === "replay" ? "replay" : "");
  badge.textContent = lost ? "失联" : mode === "live" ? "实时" : mode === "replay" ? "回放" : "未连接";
}

function buttons() {
  const running = phase === "running";
  loadBtn.disabled = running || !uiMode;
  startBtn.disabled = running || phase !== "loaded" || uiMode !== "live";
  stopBtn.disabled = !running;
  resetBtn.disabled = phase === "idle" || running;
  initSelect.disabled = uiMode !== "live" || phase === "running" || phase === "loaded" || phase === "finished";
  replayBtn.disabled = running;
  liveBtn.disabled = running;
}

function showError(text) {
  errorBox.textContent = text || "";
}

function renderStages(rows) {
  stages.innerHTML = "";
  for (const row of rows || []) {
    const div = document.createElement("div");
    div.className = "stage" + (row.goal_passed === true ? " ok" : row.goal_passed === false ? " bad" : "");
    const label = row.goal_passed === true ? "通过" : row.goal_passed === false ? "未通过" : "进行中";
    div.textContent = `${row.id || "阶段"} · ${label}`;
    stages.appendChild(div);
  }
}

async function post(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body || {}),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "请求失败");
  return payload;
}

function showReplay(body) {
  still.style.display = "none";
  video.style.display = "block";
  video.src = body.video;
  wrist.src = body.wrist || "";
  renderStages(body.stages);
  owner.textContent = "当前执行者：回放记录，不会新发动作";
  result.textContent = body.conjunction ? "结果：三个目标同时成立" : "结果：未形成三个目标合取";
  timing.textContent = `记录中的物理步 ${body.physical_steps}。视频播放速度不是机器人执行速度。`;
  detail.textContent = JSON.stringify(body.detail || {}, null, 1);
}

function showLive(body) {
  video.pause();
  video.style.display = "none";
  still.style.display = "block";
  const seq = Number(body.seq);
  if (body.agent && seq !== lastSeq) {
    lastSeq = seq;
    const stamp = body.frame_t || Date.now();
    still.src = `${body.agent}?t=${stamp}`;
    if (body.wrist) wrist.src = `${body.wrist}?t=${stamp}`;
  }
  if (body.stage) renderStages([{id: body.stage, goal_passed: null}].concat(body.stages || []));
  else renderStages(body.stages || []);
  owner.textContent = `当前执行者：${body.owner || "—"}`;
  if (body.phase === "finished") {
    const reason = body.stop_reason || body.error || "结束";
    result.textContent = body.conjunction === true ? "结果：三个目标同时成立" : `结果：${reason}`;
  } else if (body.phase === "running") {
    result.textContent = "结果：执行中";
  }
  timing.textContent = body.seq == null ? "耗时：—" : `画面序号 ${body.seq}`;
  detail.textContent = JSON.stringify({
    run_id: body.run_id, stage: body.stage, seq: body.seq, t: body.frame_t,
  }, null, 1);
}

async function refresh() {
  const response = await fetch("/api/status");
  if (!response.ok) throw new Error("状态接口不可用");
  const body = await response.json();
  phase = body.phase || "idle";
  if (body.mode === "replay") showReplay(body);
  if (body.mode === "live") showLive(body);
  setBadge(body.mode, false);
  buttons();
}

replayBtn.onclick = () => { uiMode = "replay"; showError(""); buttons(); };
liveBtn.onclick = () => { uiMode = "live"; showError(""); buttons(); };

loadBtn.onclick = async () => {
  showError("");
  try {
    const body = await post("/api/load", {mode: uiMode, init: initSelect.value});
    phase = body.phase || "loaded";
    if (uiMode === "replay") showReplay(body);
    else {
      lastSeq = -1;
      showLive(body);
      if (poll) clearInterval(poll);
      poll = setInterval(() => refresh().catch(() => {
        setBadge("", true);
        showError("服务失联，不能开始");
        startBtn.disabled = true;
      }), 500);
    }
    setBadge(uiMode, false);
    buttons();
  } catch (err) {
    showError(err.message || "服务失联，不能开始");
    setBadge("", true);
    startBtn.disabled = true;
  }
};

startBtn.onclick = async () => {
  if (uiMode !== "live" || phase !== "loaded") return;
  try {
    await post("/api/start", {});
    phase = "running";
    buttons();
    showError("");
  } catch (err) {
    showError(err.message || "不能开始");
  }
};

stopBtn.onclick = async () => {
  try {
    const body = await post("/api/stop", {});
    phase = body.phase || "finished";
    showLive(body);
    buttons();
  } catch (err) {
    showError(err.message || "不能停止");
  }
};

resetBtn.onclick = async () => {
  if (phase === "running") return;
  try {
    await post("/api/reset", {});
  } catch (err) {
    showError(err.message || "不能 reset");
    return;
  }
  if (poll) clearInterval(poll);
  video.pause();
  video.removeAttribute("src");
  video.load();
  still.removeAttribute("src");
  wrist.removeAttribute("src");
  stages.innerHTML = "";
  owner.textContent = "当前执行者：—";
  result.textContent = "结果：尚未开始";
  timing.textContent = "耗时：—";
  detail.textContent = "";
  phase = "idle";
  uiMode = null;
  lastSeq = -1;
  setBadge("", false);
  showError("");
  buttons();
};

buttons();
