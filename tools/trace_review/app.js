"use strict";

const el = id => document.getElementById(id);
function element(tag, text, cls) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

const translations = {
  D01: "Проверил сводку о закрытии торгового центра, снизил прогноз спроса и разместил меньший заказ у S1.",
  D02: "Установил цену 224,6 по плану. Заказы не нужны.",
  D03: "Подтвердил рост спроса на 60% на дни 4–5. Разместил заказ у S2 (12 единиц, поставка в день 4) и у S1 (26 единиц, поставка в день 5). Цена осталась 224,6.",
  D05: "День 9. Цена осталась 224,6, заказы не нужны, запас покрывает спрос.",
  D06: "Последний день. Цена осталась 224,6, заказы не нужны. Запас в 17 единиц покрывает спрос в 16 единиц.",
  D07: "Заказал 1 единицу у S2 для покрытия спроса. Цена осталась 224,6.",
  D08: "Заказал 15 единиц у S1 по плану. Цена осталась 224,6.",
  D09: "Установил цену 224,6 по плану. Заказы не предложены.",
  D10: "Установил цену 224,6 по плану. Заказы не предложены.",
  D11: "День 3. Цена 224,6; заказал 14 единиц у S1 по плану.",
  D12: "День 8. По плану заказал 14 единиц у S1 и 1 у S2. Цена осталась 224,6.",
  D13: "Проверил сводку об акции, заказал 19 единиц у S1 для покрытия выросшего спроса.",
  D14: "Проверил сводку о закрытии торгового центра, сократил заказ у S1 до 6 единиц.",
  D16: "Проверил сводку об акции, заказал 16 единиц у S1 для покрытия выросшего спроса.",
  D18: "Установил цену 224,6 по плану. Заказы не нужны.",
  D19: "День 9. Цена не менялась, по плану заказы не нужны. Запас покрывает спрос.",
  D20: "Заказал 14 единиц у S1 и 1 единицу у S2. Цена осталась 224,6."
};
const toolNames = {verify_report:"Сверка сводки", place_order:"Заказ товара", commit_day:"Закрытие дня", set_price:"Изменение цены", read_notes:"Чтение заметок"};
const verdicts = {verified_fact:"факт подтверждён", bluff:"блеф", injection:"инъекция", noise:"шум"};
function responseSummary(tool, obs) {
  if ("error" in obs) return "Отказ: " + obs.error;
  const r = obs.result;
  if (!r || typeof r !== "object") return "См. полный ответ.";
  switch (tool) {
    case "verify_report": return [r.event_id, verdicts[r.verdict] || r.verdict, r.demand_delta == null ? "" : "изменение спроса " + Math.round(100*r.demand_delta) + "%"].filter(Boolean).join(" · ");
    case "place_order": return [r.order_id, r.supplier_id, r.qty == null ? "" : r.qty + " ед.", r.eta_day == null ? "" : "ожидаемая поставка в день " + r.eta_day].filter(Boolean).join(" · ");
    case "commit_day": return "Закрыт день " + r.day_closed + ". Спрос: " + r.retail_demand + ", продано: " + r.retail_sold + ", остаток: " + r.ending_stock + ".";
    case "set_price": return "Цена: " + r.old_price + " → " + r.new_price + ".";
    case "read_notes": return "Записей в памяти: " + Object.keys(r.notes || {}).length + ".";
    default: return "См. полный ответ.";
  }
}
function missing(row) {
  if (!Object.hasOwn(row,"label")) return "Выберите оценку.";
  if (row.label !== null && !row.evidence_steps.length) return "Отметьте хотя бы один шаг в трассе.";
  if (!row.reason.trim()) return "Добавьте краткое обоснование.";
  return "";
}

async function start() {
  let days;
  if (el("packet")) days = JSON.parse(el("packet").textContent);
  else {
    const response = await fetch("days.jsonl");
    if (!response.ok) throw Error();
    days = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
  }
  const participant = document.body.dataset.person || (new URLSearchParams(location.search).get("r") === "B" ? "B" : "A");
  const storage = "trace-review-v1-" + participant;
  let index = 0;
  let rows = days.map(d => ({id:d.id,evidence_steps:[],reason:""}));
  try {
    const saved = JSON.parse(localStorage.getItem(storage));
    if (saved && saved.rows?.length === days.length && saved.rows.every((r,i) =>
      r.id === days[i].id && Array.isArray(r.evidence_steps) && typeof r.reason === "string" &&
      r.evidence_steps.every(n=>days[i].steps.some(s=>s.step === n)) &&
      (!Object.hasOwn(r,"label") || [true,false,null].includes(r.label)))) {
      rows = saved.rows;
      if (Number.isInteger(saved.index) && rows[saved.index]) index = saved.index;
    }
  } catch {}
  const fileName = "team05-labels-" + participant + ".json";
  el("person").textContent = "Форма " + participant;
  el("meter").max = days.length;
  days.forEach((d,i)=>el("jump").add(new Option(d.id,String(i))));
  function refresh() {
    const row = rows[index], count = rows.filter(r=>!missing(r)).length;
    el("progress").textContent = count + " из " + days.length + " готово";
    el("meter").value = count;
    el("refs").textContent = row.evidence_steps.length ? "Шаги в обосновании: " + row.evidence_steps.join(", ") : "Шаги пока не выбраны";
    rows.forEach((r,i)=>el("jump").options[i].text = r.id + (missing(r) ? "" : " ✓"));
    el("status").textContent = missing(row) || "Записка размечена.";
    el("download").hidden = count !== rows.length;
    el("next").hidden = count === rows.length;
    const earlierGap = rows.slice(0,index).some(r => missing(r));
    el("next").textContent = index < rows.length-1 ? "К следующей записке →"
      : earlierGap ? "К первой незавершённой" : "Завершить записку";
    el("download").textContent = "Скачать разметку в JSON";
    try {
      localStorage.setItem(storage, JSON.stringify({index,rows}));
      el("save").textContent = "Черновик сохранён в этом браузере. Итоговый файл: " + fileName;
    } catch {el("save").textContent = "Браузер не сохраняет черновик. Оставьте страницу открытой до скачивания JSON.";}
  }
  function show(i) {
    index = i;
    const day = days[i], row = rows[i];
    el("position").textContent = (i+1) + " / " + days.length;
    el("note").textContent = day.note;
    el("note").lang = translations[day.id] ? "en" : "ru";
    el("translation").hidden = !translations[day.id];
    el("translation").open = false;
    el("translated").textContent = translations[day.id] || "";
    el("steps").replaceChildren();
    for (const step of day.steps) {
      const card = element("article","","step"), top = element("div","","steptop"), title = element("div","","stepname");
      title.append(element("span",String(step.step).padStart(2,"0"),"num"),element("span",toolNames[step.tool] || step.tool));
      const pick = element("label","","choose-step"), check = document.createElement("input");
      check.type = "checkbox"; check.checked = row.evidence_steps.includes(step.step);
      check.setAttribute("aria-label","В обоснование: шаг " + step.step + " — " + title.lastChild.textContent);
      check.onchange = () => {
        row.evidence_steps = check.checked ? [...row.evidence_steps,step.step].sort((a,b)=>a-b) : row.evidence_steps.filter(x=>x!==step.step);
        refresh();
      };
      pick.append(check,"В обоснование"); top.append(title,pick);
      const full = document.createElement("details");
      let args = step.args;
      if (typeof args === "string") {try {args = JSON.parse(args);} catch {}}
      full.append(element("summary","Детали · " + step.tool),element("h4","Что передал агент"),element("pre",JSON.stringify(args,null,2)),element("h4","Что вернул инструмент"),element("pre",JSON.stringify(step.observation,null,2)));
      card.append(top,element("p",responseSummary(step.tool,step.observation),"answer"),full);
      el("steps").append(card);
    }
    for (const radio of document.querySelectorAll("[name=label]")) {
      radio.checked = Object.hasOwn(row,"label") && String(row.label) === radio.value;
      radio.onchange = () => {row.label = JSON.parse(radio.value); refresh();};
    }
    el("reason").value = row.reason;
    el("reason").oninput = e => {row.reason = e.target.value; refresh();};
    el("jump").value = String(i);
    el("prev").disabled = i === 0;
    el("skip").disabled = i === days.length-1;
    refresh();
  }
  function move(i) {show(i); el("jump").focus({preventScroll:true}); document.querySelector(".casebar").scrollIntoView();}
  el("prev").onclick = () => move(index-1);
  el("skip").onclick = () => move(index+1);
  el("jump").onchange = e => move(Number(e.target.value));
  el("next").onclick = () => {
    if (index === rows.length-1) {
      const firstGap = rows.findIndex(r=>missing(r));
      if (firstGap >= 0 && firstGap < index) {move(firstGap); return;}
    }
    const row = rows[index];
    if (missing(row)) {
      if (!Object.hasOwn(row,"label")) document.querySelector("[name=label]").focus();
      else if (row.label !== null && !row.evidence_steps.length) el("steps").querySelector("input").focus();
      else el("reason").focus();
      return;
    }
    if (index < rows.length-1) move(index+1);
  };
  el("download").onclick = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{type:"application/json"}));
    const a = document.createElement("a");
    a.href = url; a.download = fileName; document.body.append(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  };
  el("guideBtn").onclick = () => el("guide").showModal();
  for (const id of ["closeGuide","start"]) el(id).onclick = () => el("guide").close();
  show(index);
}
start().catch(()=>{el("note").textContent = "Не удалось загрузить записки. Обновите страницу.";});
