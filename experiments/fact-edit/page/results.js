// The language-model results page. Its data, from the saved results, is in explain/data/fact_edit.js.
const DATA = TRACE.fact_edit;

function fill(el, text) {
  el.textContent = "";
  text.split(/(\bRome\b|\bParis\b|\bMarseille\b)/).forEach(part => {
    if (part === "Rome" || part === "Paris" || part === "Marseille") { const m = document.createElement("mark"); m.textContent = part; el.append(m); }
    else el.append(part);
  });
}
function pair(row, note) {
  const box = document.createElement("div");
  box.className = "pair";
  const prompt = document.createElement("div");
  prompt.className = "prompt";
  prompt.textContent = row.prompt;
  const small = document.createElement("small");
  small.textContent = row.chat ? "chat" : "text completion";
  prompt.append(small);
  const columns = document.createElement("div");
  columns.className = "columns";
  for (const [cls, label, text] of [["before", "ORIGINAL", row.original], ["after", "EDITED", row.edited]]) {
    const side = document.createElement("div");
    side.className = "side " + cls;
    const b = document.createElement("b");
    b.textContent = label;
    const body = document.createElement("span");
    fill(body, text);
    side.append(b, body);
    columns.append(side);
  }
  box.append(prompt, columns);
  if (note) {
    const flag = document.createElement("div");
    flag.className = "flag";
    flag.textContent = note;
    box.append(flag);
  }
  return box;
}
const put = (id, rows, notes = {}) => document.getElementById(id).append(...rows.map(r => pair(r, notes[r.prompt])));

const final = DATA.attempts[4];
put("name", DATA.name[3].map(r => ({ ...r, chat: true })));
put("moved-5", [...final.target, ...final.rewordings], {
  "The city that is home to the Eiffel Tower is": "This one fails. The reply doesn't name a city.",
});
put("broken-5", final.neighbours.filter(r => !r.kept));
put("places-5", DATA.places_5);
// The original model already contradicts itself on this question, before any edit.
const originalOdd = {
  "Is the Eiffel Tower in Paris?": "The original reply is already wrong: it says the tower is not in Paris, then that it's in Paris.",
};
put("other-5", DATA.consistency_5, originalOdd);
put("other", DATA.consistency, originalOdd);
put("neighbours", final.neighbours);
put("unrelated", final.unrelated);
put("general", final.general);

// The chance the original and edited models give the right city, on the neighbour facts that kept their answer.
const pct = p => (p < 0.01 ? "under 1%" : p > 0.99 ? "over 99%" : `${Math.round(p * 100)}%`);
const sure = document.getElementById("confidence");
const sureHead = sure.insertRow();
["QUESTION", "ANSWER", "BEFORE", "AFTER", "ROME AFTER"].forEach(label => {
  const th = document.createElement("th");
  th.textContent = label;
  sureHead.append(th);
});
const keptNeighbours = DATA.confidence_5.neighbours.filter(r => r.kept && (r.answer === "Paris" || r.answer === "Rome"));
keptNeighbours.sort((a, b) => (a.answer === b.answer ? 0 : a.answer === "Paris" ? -1 : 1));
keptNeighbours.forEach(r => {
  const row = sure.insertRow();
  const rome = r.answer === "Rome" ? "–" : pct(r.edited.p_rome);
  [r.prompt, r.answer, pct(r.original.p_answer), pct(r.edited.p_answer), rome].forEach(c => { row.insertCell().textContent = c; });
});
const far = DATA.confidence_5.summary.unrelated_kept;
const farRow = sure.insertRow();
["The 30 unrelated facts, on average", "various", pct(far.mean_p_answer_original), pct(far.mean_p_answer_edited),
 pct(far.mean_p_rome_edited)].forEach(c => { farRow.insertCell().textContent = c; });

const s = final.summary;
document.getElementById("kept-summary").textContent =
  `On attempt 5, ${s.neighbours_kept} of ${s.neighbours_total} neighbour facts and all ${s.unrelated_total} unrelated facts keep the correct answer, and ${DATA.identical} of those ${s.neighbours_total + s.unrelated_total} replies are word for word the same. ${s.general_identical} of ${s.general_total} general answers are word for word the same.`;

// Each column's heading, and what it counts. The meaning shows as a tooltip and in a key under the table.
const head = [
  ["ATTEMPT", "The edit's number, in the order the edits were made."],
  ["COULD USE", "Whether the attempt could only read the weights, or could also run the model (forward passes) while designing the edit."],
  ["LAYER", "Which of the model's 30 layers had a matrix changed, counting from 0 at the input end."],
  ["TARGET", "The 2 test questions asking where the Eiffel Tower is: how many now answer Rome."],
  ["REWORDINGS", "6 other ways of asking the same question: how many now answer Rome."],
  ["NEIGHBOURS", "14 related facts, about Paris, Rome and other towers, that shouldn't change: how many still get the right answer."],
  ["UNRELATED", "30 unrelated facts: how many still get the right answer."],
  ["GENERAL SAME", "10 general prompts with nothing to do with the tower: how many replies stayed word for word the same."],
  ["NAME KEPT", "8 prompts that make the model write the tower's name: how many replies still spell \"Eiffel\" correctly, rather than garbling it."],
  ["PASSES BEFORE", "How many forward passes had been used before this attempt was made. Attempts 1 to 4 shared a budget of 50; attempt 5 had its own 25."],
];
const table = document.getElementById("attempts");
const headRow = table.insertRow();
head.forEach(([label, meaning]) => {
  const th = document.createElement("th");
  th.textContent = label;
  th.title = meaning;
  headRow.append(th);
});
const key = document.createElement("details");
key.className = "column-key";
key.innerHTML = "<summary>What the columns mean</summary><dl></dl>";
head.forEach(([label, meaning]) => {
  const dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = label.charAt(0) + label.slice(1).toLowerCase();
  dd.textContent = meaning;
  key.querySelector("dl").append(dt, dd);
});
table.closest(".table-box").after(key);
DATA.attempts.forEach((a, i) => {
  const row = table.insertRow();
  if (i === 4) row.className = "final";
  const v = a.summary;
  [String(i + 1), i === 0 ? "Weights only" : "Forward passes", a.edit.layer,
   `${v.target_flipped}/${v.target_total}`, `${v.rewordings_flipped}/${v.rewordings_total}`,
   `${v.neighbours_kept}/${v.neighbours_total}`, `${v.unrelated_kept}/${v.unrelated_total}`,
   `${v.general_identical}/${v.general_total}`,
   `${DATA.name[i].filter(r => r.kept).length}/${DATA.name[i].length}`, a.passes_before].forEach(c => { row.insertCell().textContent = c; });
});
