const tracks = [];
const body = document.querySelector("#tracks");
const empty = document.querySelector("#empty");
const loadError = document.querySelector("#load-error");
const analyzeError = document.querySelector("#analyze-error");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const output = document.querySelector("#output");

const conditions = [
  ["sum", "Sum"],
  ["no_ref", "No reference"],
  ["with_ref", "With reference"],
  ["practice", "Practice"],
  ["other", "Other"],
];

function showError(node, message) {
  node.hidden = !message;
  node.textContent = message || "";
}

function addFiles(paths) {
  paths.forEach((path) => {
    if (tracks.some((track) => track.path === path)) return;
    const name = path.split(/[/\\]/).pop();
    let condition = "other";
    const lower = name.toLowerCase();
    if (lower.includes("no_ref") || lower.includes("noref")) condition = "no_ref";
    if (lower.includes("with_ref") || lower.includes("withref")) condition = "with_ref";
    if (lower.includes("sum")) condition = "sum";
    tracks.push({
      path,
      condition,
      engineer_id: "",
      tags: "",
      is_baseline: false,
    });
  });
  if (tracks.filter((track) => track.condition === "sum").length === 1) {
    tracks.forEach((track) => {
      track.is_baseline = track.condition === "sum";
    });
  }
  render();
}

function render() {
  body.replaceChildren();
  empty.hidden = tracks.length > 0;
  tracks.forEach((track, index) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td><input type="radio" name="baseline" ${track.is_baseline ? "checked" : ""} aria-label="Baseline"></td>
      <td class="file"></td>
      <td><select aria-label="Condition"></select></td>
      <td><input type="text" aria-label="Engineer" value=""></td>
      <td><input type="text" aria-label="Tags" value=""></td>
      <td><button type="button" class="ghost">Remove</button></td>`;
    row.querySelector(".file").textContent = track.path.split(/[/\\]/).pop();
    row.querySelector(".file").title = track.path;
    const select = row.querySelector("select");
    conditions.forEach(([value, label]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      option.selected = value === track.condition;
      select.append(option);
    });
    const [engineer, tags] = row.querySelectorAll('input[type="text"]');
    engineer.value = track.engineer_id;
    tags.value = track.tags;
    row.querySelector('input[type="radio"]').addEventListener("change", () => {
      tracks.forEach((item, itemIndex) => {
        item.is_baseline = itemIndex === index;
      });
    });
    select.addEventListener("change", () => {
      track.condition = select.value;
    });
    engineer.addEventListener("input", () => {
      track.engineer_id = engineer.value;
    });
    tags.addEventListener("input", () => {
      track.tags = tags.value;
    });
    row.querySelector("button").addEventListener("click", () => {
      tracks.splice(index, 1);
      render();
    });
    body.append(row);
  });
}

document.querySelector("#scan-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError(loadError, "");
  const response = await fetch("/api/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: document.querySelector("#folder").value }),
  });
  const payload = await response.json();
  if (!response.ok) {
    showError(loadError, payload.error);
    return;
  }
  addFiles(payload.files);
});

document.querySelector("#upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError(loadError, "");
  const data = new FormData();
  const selected = document.querySelector("#files").files;
  [...selected].forEach((file) => data.append("files", file));
  const response = await fetch("/api/upload", { method: "POST", body: data });
  const payload = await response.json();
  if (!response.ok) {
    showError(loadError, payload.error);
    return;
  }
  addFiles(payload.files);
});

document.querySelector("#analyze").addEventListener("click", async () => {
  showError(analyzeError, "");
  results.hidden = true;
  if (!tracks.length) {
    showError(analyzeError, "Add at least one file.");
    return;
  }
  const baselines = tracks.filter((track) => track.is_baseline);
  if (baselines.length !== 1 || baselines[0].condition !== "sum") {
    showError(analyzeError, "Mark exactly one file as the baseline, and set its condition to Sum.");
    return;
  }
  status.textContent = "Measuring…";
  const response = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      output_dir: output.value.trim(),
      tracks,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    status.textContent = "";
    showError(analyzeError, payload.error);
    return;
  }
  poll(payload.job_id);
});

async function poll(jobId) {
  const response = await fetch(`/api/jobs/${jobId}`);
  const payload = await response.json();
  if (payload.status === "running") {
    status.textContent = "Measuring…";
    setTimeout(() => poll(jobId), 800);
    return;
  }
  if (payload.status === "error") {
    status.textContent = "";
    showError(analyzeError, payload.error);
    return;
  }
  status.textContent = "Saved.";
  showResults(payload.result);
}

function showResults(result) {
  results.hidden = false;
  const downloads = document.querySelector("#downloads");
  downloads.replaceChildren();
  [
    ["features.csv — one row per file", result.wide_csv],
    ["features_long.csv — one row per variable", result.long_csv],
    ["descriptives.csv — mean and spread by tag", result.descriptives_csv],
  ].forEach(([label, file]) => {
    const link = document.createElement("a");
    link.href = `/files/${file}`;
    link.textContent = label;
    link.download = file.split("/").pop();
    downloads.append(link);
  });
  const gallery = document.querySelector("#gallery");
  gallery.replaceChildren();
  result.figures.forEach((file) => {
    const figure = document.createElement("figure");
    const link = document.createElement("a");
    link.href = `/files/${file}`;
    const image = document.createElement("img");
    image.src = `/files/${file}`;
    image.alt = file;
    link.append(image);
    const caption = document.createElement("figcaption");
    caption.textContent = file.replace("figures/", "");
    figure.append(link, caption);
    gallery.append(figure);
  });
}
