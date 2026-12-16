const screens = ["welcome","quiz","loading","results"];
let questions = [];
let answers = {};
let current = 0;
let selected = null;
let testId = null;

const $ = (id) => document.getElementById(id);
function showScreen(name) {
  screens.forEach(s => $(s).classList.toggle("hidden", s !== name));
  window.scrollTo({top:0, behavior:"smooth"});
}
function renderQuestion() {
  const q = questions[current];
  selected = answers[q.id] || null;
  $("questionCounter").textContent = `${String(current+1).padStart(2,"0")} / ${questions.length}`;
  $("progressBar").style.width = `${(current/questions.length)*100}%`;
  $("levelPill").textContent = q.level.replace("-", "–");
  $("topicLabel").textContent = q.topic.toUpperCase();
  $("questionText").textContent = q.question;
  $("options").innerHTML = "";
  q.options.forEach(opt => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "option" + (selected === opt.value ? " selected" : "");
    button.innerHTML = `<span class="option-key">${opt.value}</span><span></span>`;
    button.querySelector("span:last-child").textContent = opt.label;
    button.addEventListener("click", () => {
      selected = opt.value;
      answers[q.id] = opt.value;
      renderOptionsSelection();
    });
    $("options").appendChild(button);
  });
  $("backBtn").style.visibility = current === 0 ? "hidden" : "visible";
  $("nextBtn").disabled = !selected;
  $("nextBtn").innerHTML = current === questions.length-1 ? 'ЗАВЕРШИТЬ <span>↗</span>' : 'ДАЛЕЕ <span>→</span>';
}
function renderOptionsSelection() {
  [...$("options").children].forEach(btn => {
    btn.classList.toggle("selected", btn.querySelector(".option-key").textContent === selected);
  });
  $("nextBtn").disabled = !selected;
}
async function startTest() {
  try {
    const response = await fetch("/api/questions");
    if (!response.ok) throw new Error("Не удалось загрузить вопросы");
    const payload = await response.json();
    questions = payload.questions;
    testId = payload.test_id;
    answers = {}; current = 0;
    renderQuestion(); showScreen("quiz");
  } catch (e) {
    alert("Не удалось загрузить тест. Проверь, запущен ли сервер KnowGap.");
  }
}
function renderResults(result) {
  $("scoreValue").textContent = result.percentage;
  $("correctCount").textContent = `${result.correct} из ${result.total} правильных ответов`;
  $("levelValue").textContent = result.estimated_level;
  $("topicChart").innerHTML = "";
  result.topics.forEach(t => {
    const row = document.createElement("div");
    row.className = "topic-row";
    const name = document.createElement("div"); name.className = "topic-name"; name.textContent = t.topic;
    const track = document.createElement("div"); track.className = "bar-track";
    const fill = document.createElement("div"); fill.className = "bar-fill" + (t.has_gap ? " warn" : "");
    fill.style.width = `${t.accuracy}%`; track.appendChild(fill);
    const value = document.createElement("div"); value.className = "topic-value"; value.textContent = `${t.accuracy}%`;
    row.append(name, track, value);
    const status = document.createElement("div");
    status.className = "topic-status";
    status.textContent = `Уверенность: ${t.confidence}`;
    row.appendChild(status);
    $("topicChart").appendChild(row);
  });
  const gapText = $("gapText");
  gapText.innerHTML = "";
  const recommendations = Array.isArray(result.recommendations) ? result.recommendations : [];
  if (recommendations.length === 0) {
    const needsPractice = (result.topics || []).filter(t => t.accuracy < 85);
    if (needsPractice.length === 0) {
      gapText.textContent = "Отличный результат! По итогам теста выраженных затруднений не обнаружено. Продолжай практиковаться на новых заданиях.";
    } else {
      const intro = document.createElement("p");
      intro.className = "recommendation-intro";
      intro.textContent = "Рекомендуем повторить следующие темы:";
      gapText.appendChild(intro);
      const list = document.createElement("ul");
      list.className = "recommendation-list priority";
      needsPractice.forEach(t => {
        const item = document.createElement("li");
        item.textContent = `${t.topic} — повтори задания по этому направлению`;
        list.appendChild(item);
      });
      gapText.appendChild(list);
    }
  } else {
    const intro = document.createElement("p");
    intro.className = "recommendation-intro";
    intro.textContent = "Повтори конкретные темы, в заданиях по которым были допущены ошибки:";
    gapText.appendChild(intro);

    const list = document.createElement("ul");
    list.className = "recommendation-list priority";
    recommendations.forEach(rec => {
      const item = document.createElement("li");
      const strong = document.createElement("strong");
      strong.textContent = rec.topic;
      const detail = document.createElement("span");
      detail.textContent = ` — ${rec.subtopic}`;
      item.append(strong, detail);
      list.appendChild(item);
    });
    gapText.appendChild(list);
  }
  $("resultNote").textContent = result.note;
  showScreen("results");
}
async function submitTest() {
  showScreen("loading");
  try {
    const response = await fetch("/api/submit", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({test_id:testId, answers})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Ошибка обработки результатов");
    renderResults(result);
  } catch(e) {
    alert(e.message);
    showScreen("quiz");
  }
}
$("startBtn").addEventListener("click", startTest);
$("nextBtn").addEventListener("click", () => {
  if (!selected) return;
  if (current < questions.length-1) { current++; renderQuestion(); }
  else submitTest();
});
$("backBtn").addEventListener("click", () => {
  if (current > 0) { current--; renderQuestion(); }
});
function restart() { startTest(); }
$("restartBtn").addEventListener("click", restart);
$("homeBtn").addEventListener("click", () => showScreen("welcome"));
$("brandHome").addEventListener("click", e => {e.preventDefault(); showScreen("welcome");});
