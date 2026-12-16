const screens=["welcome","quiz","loading","results"];
let questions=[],answers={},current=0,selected=null,testId=null,stage="initial";
const $=id=>document.getElementById(id);
function showScreen(name){screens.forEach(s=>$(s).classList.toggle("hidden",s!==name));window.scrollTo({top:0,behavior:"smooth"});}
function renderQuestion(){
  const q=questions[current]; selected=answers[q.id]||null;
  $("questionCounter").textContent=`${String(current+1).padStart(2,"0")} / ${questions.length}`;
  $("progressBar").style.width=`${((current+1)/questions.length)*100}%`;
  $("levelPill").textContent=q.level.replace("-","–");
  $("topicLabel").textContent=`${q.topic.toUpperCase()} · ${q.subtopic}`;
  $("questionText").textContent=q.question; $("options").innerHTML="";
  q.options.forEach(opt=>{
    const b=document.createElement("button");b.type="button";b.className="option"+(selected===opt.value?" selected":"");
    b.innerHTML=`<span class="option-key">${opt.value}</span><span></span>`;
    b.querySelector("span:last-child").textContent=opt.label;
    b.addEventListener("click",()=>{selected=opt.value;answers[q.id]=opt.value;renderSelection();});
    $("options").appendChild(b);
  });
  $("backBtn").style.visibility=current===0?"hidden":"visible";
  $("nextBtn").disabled=!selected;
  $("nextBtn").innerHTML=current===questions.length-1?"ЗАВЕРШИТЬ <span>↗</span>":"ДАЛЕЕ <span>→</span>";
}
function renderSelection(){
  [...$("options").children].forEach(b=>b.classList.toggle("selected",b.querySelector(".option-key").textContent===selected));
  $("nextBtn").disabled=!selected;
}
async function startTest(){
  try{
    const r=await fetch("/api/questions");if(!r.ok)throw new Error("Не удалось загрузить тест");
    const p=await r.json();questions=p.questions;testId=p.test_id;answers={};current=0;stage="initial";
    renderQuestion();showScreen("quiz");
  }catch(e){alert("Не удалось загрузить тест. Проверь, запущен ли сервер KnowGap.");}
}
function appendTopicBar(topic){
  const row=document.createElement("div");row.className="topic-row";
  const name=document.createElement("div");name.className="topic-name";name.textContent=topic.topic;
  const track=document.createElement("div");track.className="bar-track";
  const fill=document.createElement("div");fill.className="bar-fill";fill.style.width=`${topic.accuracy}%`;track.appendChild(fill);
  const val=document.createElement("div");val.className="topic-value";val.textContent=`${topic.correct}/10`;
  row.append(name,track,val);$("topicChart").appendChild(row);
}
function renderML(findings){
  const host=$("mlFindings");host.innerHTML="";
  findings.forEach(item=>{
    const box=document.createElement("div");box.className="ml-item";
    const top=document.createElement("div");top.className="ml-item-top";
    const name=document.createElement("strong");name.textContent=item.subtopic;
    const value=document.createElement("b");value.textContent=`${item.gap_probability}%`;
    top.append(name,value);
    const track=document.createElement("div");track.className="ml-track";
    const fill=document.createElement("div");fill.className="ml-fill "+item.severity;fill.style.width=`${item.gap_probability}%`;track.appendChild(fill);
    box.append(top,track);host.appendChild(box);
  });
}
function renderRecommendations(items){
  const host=$("gapText");host.innerHTML="";
  if(!items.length){
    const p=document.createElement("p");p.textContent="По оценке модели наиболее выраженные сигналы пробелов не выделились. Ниже в окне ML всё равно показаны вероятности по всем подтемам — начни с тех, где значение выше.";host.appendChild(p);return;
  }
  const p=document.createElement("p");p.className="recommendation-intro";p.textContent="В первую очередь стоит повторить:";host.appendChild(p);
  const ul=document.createElement("ul");ul.className="recommendation-list priority";
  items.slice(0,5).forEach(x=>{const li=document.createElement("li");li.textContent=`${x.topic} — ${x.subtopic} (вероятность пробела ${x.gap_probability}%)`;ul.appendChild(li);});
  host.appendChild(ul);
}
function encouragementFor(score){
  if(score === 40) return "Похоже, ты гений!";
  if(score >= 35) return "Ты молодец! Отличный результат!";
  if(score >= 25) return "Очень хороший результат! Так держать!";
  if(score >= 15) return "Неплохо, есть над чем поработать!";
  if(score >= 1) return "Есть пробелы, но всё можно подтянуть. Начни с рекомендаций ниже!";
  return "Похоже, английский пока даётся непросто. Начнём с основ...";
}
function renderResults(result){
  $("scoreValue").textContent=result.percentage;
  $("correctCount").textContent=`${result.correct}/${result.total}`;
  $("levelValue").textContent=result.estimated_level;
  $("topicChart").innerHTML="";
  (result.topics||[]).forEach(appendTopicBar);
  const baseScore = Number(result.initial_correct ?? result.correct);
  $("encouragementText").textContent = encouragementFor(baseScore);
  renderML(result.ml_findings||[]);
  renderRecommendations(result.recommendations||[]);
  $("resultNote").textContent=result.note;
  showScreen("results");
}
async function submitInitial(){
  showScreen("loading");
  try{
    const r=await fetch("/api/submit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({test_id:testId,answers})});
    const p=await r.json();if(!r.ok)throw new Error(p.error||"Ошибка обработки ответов");
    if(p.followup_required){
      stage="extra";questions=p.questions;answers={};current=0;
      renderQuestion();showScreen("quiz");
    }else renderResults(p.result);
  }catch(e){alert(e.message);showScreen("quiz");}
}
async function submitExtra(){
  showScreen("loading");
  try{
    const r=await fetch("/api/complete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({test_id:testId,answers})});
    const p=await r.json();if(!r.ok)throw new Error(p.error||"Ошибка обработки дополнительных ответов");
    renderResults(p);
  }catch(e){alert(e.message);showScreen("quiz");}
}
$("startBtn").addEventListener("click",startTest);
$("nextBtn").addEventListener("click",()=>{if(!selected)return;if(current<questions.length-1){current++;renderQuestion();}else if(stage==="initial")submitInitial();else submitExtra();});
$("backBtn").addEventListener("click",()=>{if(current>0){current--;renderQuestion();}});
$("restartBtn").addEventListener("click",startTest);
$("homeBtn").addEventListener("click",()=>showScreen("welcome"));
$("brandHome").addEventListener("click",e=>{e.preventDefault();showScreen("welcome");});
