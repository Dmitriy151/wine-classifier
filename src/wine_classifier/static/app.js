const byId = (id) => document.getElementById(id);
const error = byId("error");
const showError = (text) => { error.textContent = text; error.hidden = false; };
const clearResult = () => { byId("result").hidden = true; byId("empty").hidden = false; error.hidden = true; };

async function initialize() {
  try {
    const response = await fetch("/metadata");
    if (!response.ok) throw new Error("Модель не готова. Обучите её и перезапустите сервис.");
    const meta = await response.json();
    meta.features.forEach((feature, i) => {
      const label = document.createElement("label");
      label.textContent = feature.label;
      const input = document.createElement("input");
      Object.assign(input, {type: "number", min: "0", max: "10000", step: "any", required: true, id: `feature-${i}`, name: feature.name});
      input.title = feature.name;
      input.addEventListener("input", clearResult);
      label.append(input);
      byId("fields").append(label);
    });
    const fill = (example) => {
      example.values.forEach((value, i) => { byId(`feature-${i}`).value = value; });
      clearResult();
    };
    meta.examples.forEach((example) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `Пример · ${example.label.toLowerCase()}`;
      button.addEventListener("click", () => fill(example));
      byId("examples").append(button);
    });
    fill(meta.examples[0]);
    byId("accuracy").textContent = `${(meta.metrics.accuracy * 100).toFixed(1)}%`;
    byId("split").textContent = `Обучение: ${meta.metrics.train_samples} образца. Holdout: ${meta.metrics.test_samples}. Split: seed 42, stratify. Примеры взяты из исходного набора.`;
    byId("health").textContent = `● Модель готова · ${meta.metrics.model_id}`;
    byId("submit").disabled = false;
  } catch (e) {
    byId("health").textContent = "Сервис не готов";
    showError(e.message);
  }
}

byId("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  clearResult();
  byId("submit").disabled = true;
  try {
    const values = Array.from(byId("fields").querySelectorAll("input"), (input) => Number(input.value));
    const response = await fetch("/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({values})});
    if (!response.ok) throw new Error(response.status === 422 ? "Проверьте 13 численных значений в диапазоне от 0 до 10 000." : "Сервис не смог выполнить запрос. Проверьте его состояние.");
    const data = await response.json();
    byId("label").textContent = data.label;
    byId("probabilities").replaceChildren();
    data.probabilities.forEach((p) => {
      const row = document.createElement("div"); row.className = "probability";
      const caption = document.createElement("div");
      const label = document.createElement("span"); label.textContent = p.label;
      const percent = document.createElement("span"); percent.textContent = `${(p.value * 100).toFixed(1)}%`;
      caption.append(label, percent);
      const track = document.createElement("div"); track.className = "track";
      const bar = document.createElement("div"); bar.className = "bar"; bar.style.width = `${p.value * 100}%`;
      track.append(bar); row.append(caption, track); byId("probabilities").append(row);
    });
    byId("json").textContent = JSON.stringify(data, null, 2);
    byId("empty").hidden = true;
    byId("result").hidden = false;
  } catch (e) { showError(e.message); }
  finally { byId("submit").disabled = false; }
});
initialize();
