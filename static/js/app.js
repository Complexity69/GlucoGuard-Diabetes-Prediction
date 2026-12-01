const form = document.getElementById('prediction-form');
const errorBox = document.getElementById('form-error');
let comparisonChart, importanceChart, dashboardData;

const modelDescriptions = {
  'Logistic Regression': 'A linear model that estimates class probability using a weighted combination of the input features.',
  'Random Forest': 'An ensemble of decision trees whose predictions are combined to improve robustness.',
  'Gradient Boosting': 'A sequential ensemble that builds trees to correct errors made by earlier trees.'
};
const pct = value => (Number(value) * 100).toFixed(1) + '%';

async function loadDashboard() {
  const response = await fetch('/api/metrics');
  if (!response.ok) throw new Error('Could not load model metrics.');
  const data = await response.json();
  dashboardData = data;
  document.getElementById('dataset-count').textContent = data.dataset_rows;
  document.getElementById('model-name').textContent = data.best_model;
  document.getElementById('auc-score').textContent = pct(data.results[data.best_model].roc_auc);
  buildComparisonChart(data);
  renderModelTable(data);
  populateMatrix(data);
  renderImportance(data, document.getElementById('model-select').value);
  document.getElementById('model-select').addEventListener('change', event => {
    document.getElementById('model-hint').textContent = modelDescriptions[event.target.value];
    document.getElementById('model-name').textContent = event.target.value;
    document.getElementById('auc-score').textContent = pct(dashboardData.results[event.target.value].roc_auc);
    renderImportance(dashboardData, event.target.value);
  });
}
function buildComparisonChart(data) {
  if (comparisonChart) comparisonChart.destroy();
  const labels = Object.keys(data.results);
  comparisonChart = new Chart(document.getElementById('comparison-chart'), {
    type:'bar',
    data:{labels,datasets:[
      {label:'Accuracy',data:labels.map(k=>data.results[k].accuracy),backgroundColor:'#28b99c',borderRadius:7},
      {label:'ROC-AUC',data:labels.map(k=>data.results[k].roc_auc),backgroundColor:'#e9a66c',borderRadius:7},
      {label:'F1 score',data:labels.map(k=>data.results[k].f1),backgroundColor:'#8a8cf5',borderRadius:7}
    ]},
    options:{responsive:true,maintainAspectRatio:false,animation:{duration:850},plugins:{legend:{position:'bottom',labels:{usePointStyle:true,boxWidth:7}}},
      scales:{y:{min:0,max:1,grid:{color:'rgba(140,160,170,.16)'}},x:{grid:{display:false}}}}
  });
}
function renderModelTable(data) {
  const rows = Object.entries(data.results).map(([name,m]) => `
    <tr><td><strong>${name}</strong>${name===data.best_model?'<span class="winner-tag">TOP ROC-AUC</span>':''}</td>
    <td>${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td>
    <td>${pct(m.f1)}</td><td><b>${pct(m.roc_auc)}</b></td><td>${Number(m.training_seconds||0).toFixed(3)} s</td></tr>`).join('');
  document.getElementById('model-table-body').innerHTML = rows;
  const best = data.results[data.best_model];
  document.getElementById('best-model-note').innerHTML =
    `<span class="section-index">TOP ROC-AUC</span><h4>${data.best_model}</h4>
     <div class="best-score">${pct(best.roc_auc)}</div>
     <p>Highest ROC-AUC on this fixed test split. This does not make it universally best: recall, precision and the project goal matter too.</p>`;
}
function populateMatrix(data) {
  const select = document.getElementById('matrix-model');
  select.innerHTML = Object.keys(data.results).map(n=>`<option>${n}</option>`).join('');
  select.value = data.best_model;
  select.addEventListener('change', () => renderMatrix(data, select.value));
  renderMatrix(data, select.value);
}
function renderMatrix(data, name) {
  const m = data.results[name].confusion_matrix;
  document.getElementById('confusion-matrix').innerHTML =
    `<div class="matrix-corner"></div><div class="matrix-head">Predicted 0</div><div class="matrix-head">Predicted 1</div>
     <div class="matrix-head">Actual 0</div><div class="matrix-cell">${m[0][0]}<small>True negative</small></div><div class="matrix-cell">${m[0][1]}<small>False positive</small></div>
     <div class="matrix-head">Actual 1</div><div class="matrix-cell">${m[1][0]}<small>False negative</small></div><div class="matrix-cell">${m[1][1]}<small>True positive</small></div>`;
}
function renderImportance(data, name) {
  const rows = (data.feature_importance[name] || []).slice(0,8).reverse();
  if (importanceChart) importanceChart.destroy();
  importanceChart = new Chart(document.getElementById('importance-chart'), {
    type:'bar',data:{labels:rows.map(x=>x.feature),datasets:[{label:'Relative importance',data:rows.map(x=>x.importance),backgroundColor:'#36b99d',borderRadius:5}]},
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},
      scales:{x:{beginAtZero:true,grid:{color:'rgba(140,160,170,.16)'}},y:{grid:{display:false}}}}
  });
}

form.addEventListener('submit', async event => {
  event.preventDefault(); errorBox.hidden = true;
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true; button.querySelector('span').textContent = 'Processing…';
  const payload = Object.fromEntries(new FormData(form).entries());
  try {
    const response = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw new Error((data.details || [data.error]).join(' '));
    document.getElementById('empty-result').hidden = true;
    document.getElementById('prediction-result').hidden = false;
    const positive = data.prediction === 1;
    const badge = document.getElementById('result-badge');
    badge.textContent = positive ? 'CLASS 1 · POSITIVE' : 'CLASS 0 · NEGATIVE';
    badge.className = 'result-badge' + (positive ? ' positive' : '');
    document.getElementById('result-title').textContent = positive ? 'Positive class predicted' : 'Negative class predicted';
    document.getElementById('result-description').textContent = positive
      ? 'The selected model placed this input in the dataset’s diabetes-positive class.'
      : 'The selected model placed this input in the dataset’s diabetes-negative class.';
    document.getElementById('result-model').textContent = data.model;
    document.getElementById('probability-value').textContent = data.probability + '%';
    document.getElementById('probability-meter').style.width = data.probability + '%';
    document.getElementById('probability-meter').style.background = positive ? '#e9a66c' : '#28b99c';
    await refreshHistory();
  } catch(err) { errorBox.textContent = err.message; errorBox.hidden = false; }
  finally { button.disabled = false; button.querySelector('span').textContent = 'Run prediction'; }
});

async function refreshHistory() {
  const response = await fetch('/api/history'); const rows = await response.json();
  const list = document.getElementById('history-list');
  if (!rows.length) { list.innerHTML='<div class="history-empty">No predictions yet.</div>'; return; }
  list.innerHTML = rows.slice(0,8).map(row => `
    <div class="history-row"><div><b>${row.label}</b><small>${row.timestamp} · ${row.model} · ${row.probability}% positive probability</small></div>
    <span class="history-chip ${row.prediction?'positive':''}">Class ${row.prediction}</span></div>`).join('');
}
document.getElementById('clear-history').addEventListener('click', async () => {
  await fetch('/api/history',{method:'DELETE'}); refreshHistory();
});

document.getElementById('batch-form').addEventListener('submit', async event => {
  event.preventDefault();
  const message = document.getElementById('batch-message');
  const file = document.getElementById('csv-file').files[0];
  if (!file) { message.textContent='Choose a CSV file first.'; return; }
  const body = new FormData(); body.append('file',file);
  body.append('model',document.getElementById('batch-model').value);
  message.textContent='Analysing file…';
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    const response = await fetch('/api/batch',{method:'POST',body});
    if (!response.ok) { const err=await response.json(); throw new Error(err.error); }
    const blob=await response.blob(), url=URL.createObjectURL(blob);
    const a=document.createElement('a'); a.href=url; a.download='diabetes_batch_predictions.csv'; a.click();
    URL.revokeObjectURL(url); message.textContent='Complete — predictions downloaded using '+document.getElementById('batch-model').value+'.';
  } catch(err) { message.textContent=err.message; }
  finally { button.disabled=false; }
});
loadDashboard().catch(err => console.error('Dashboard could not load:',err));
refreshHistory();
