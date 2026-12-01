const badge = document.querySelector("#modeBadge");
const loadBtn = document.querySelector("#loadBtn");
const startBtn = document.querySelector("#startBtn");
const stopBtn = document.querySelector("#stopBtn");
const resetBtn = document.querySelector("#resetBtn");
const errorBox = document.querySelector("#error");
const video = document.querySelector("#mainView");
const stages = document.querySelector("#stages");
const owner = document.querySelector("#owner");
const result = document.querySelector("#result");
const timing = document.querySelector("#timing");
const detail = document.querySelector("#detail");
const wrist = document.querySelector("#wristView");

let state = "idle";
let loaded = null;
let poll = null;

function setBadge(mode) {
  badge.className = "badge " + (mode === "live" ? "live" : mode === "replay" ? "replay" : "");
  badge.textContent = mode === "live" ? "实时" : mode === "replay" ? "回放" : "未连接";
}

function buttons() {
  const running = state === "running";
  loadBtn.disabled = running || state === "loaded" || state === "finished";
  startBtn.disabled = running || state === "finished" || !(loaded && (loaded.live_available === true || loaded.mode === "replay"));
  stopBtn.disabled = !running;
  resetBtn.disabled = state === "idle";
  document.querySelector("#initSelect").disabled = true;
}

function showError(text) {
  errorBox.textContent = text || "";
}

function renderStages(rows) {
  stages.innerHTML = "";
  for (const row of rows || []) {
    const div = document.createElement("div");
    div.className = "stage" + (row.goal_passed === true ? " ok" : row.goal_passed === false ? " bad" : "");
    div.textContent = `${row.id} · ${row.goal_passed === true ? "通过" : row.goal_passed === false ? "未通过" : "未知"}`;
    stages.appendChild(div);
  }
}

async function refresh() {
  const response = await fetch("/api/status");
  if (!response.ok) throw new Error("状态接口不可用");
  return response.json();
}

loadBtn.onclick = async () => {
  showError("");
  try {
    const body = await refresh();
    if (body.mode !== "replay" && body.mode !== "live") {
      showError("没有可加载的回放，实时服务也不可用");
      state = "idle";
      buttons();
      return;
    }
    loaded = body;
    state = "loaded";
    setBadge(body.mode);
    renderStages(body.stages);
    detail.textContent = JSON.stringify(body.detail || {}, null, 1);
    owner.textContent = body.mode === "replay"
      ? "当前执行者：已加载回放，尚未播放"
      : "当前执行者：实时服务";
    buttons();
  } catch (err) {
    showError("服务失联，不能开始");
    setBadge("");
    startBtn.disabled = true;
  }
};

startBtn.onclick = async () => {
  if (!loaded) return;
  if (loaded.mode === "replay") {
    setBadge("replay");
    video.src = loaded.video;
    wrist.src = loaded.wrist || "";
    video.play();
    owner.textContent = "当前执行者：回放记录，不会新发动作";
    result.textContent = loaded.conjunction ? "结果：三个目标同时成立" : "结果：未形成三个目标合取";
    timing.textContent = `记录中的物理步 ${loaded.physical_steps}。视频播放速度不是机器人执行速度。`;
    state = "running";
    buttons();
    video.onended = () => { state = "finished"; buttons(); };
    return;
  }
  showError("实时服务不可用，页面不会改播旧视频。");
  startBtn.disabled = true;
};

stopBtn.onclick = () => {
  if (video) video.pause();
  state = "finished";
  buttons();
};

resetBtn.onclick = () => {
  if (poll) clearInterval(poll);
  if (video) video.pause();
  video.removeAttribute("src");
  video.load();
  wrist.removeAttribute("src");
  stages.innerHTML = "";
  owner.textContent = "当前执行者：—";
  result.textContent = "结果：尚未开始";
  timing.textContent = "耗时：—";
  detail.textContent = "";
  loaded = null;
  state = "idle";
  setBadge("");
  showError("");
  buttons();
};

buttons();
