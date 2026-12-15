'use strict';
/** 按页面元素的 ID 查找节点。 */
const el = id => document.getElementById(id);
const example = 'At Island Pops, soursop and rum raisin ice creams are served beneath a sorbet of sorrel.';
let mode = 'text';
let gallery = [];
let selectedImage = null;
let previewURL = null;
let pending = null;

/** 显示检索进度或错误提示。 */
function status(text, error = false) {
  el('status').textContent = text;
  el('status').classList.toggle('error', error);
}

/** 取消未完成的请求并收起上一轮结果。 */
function clearResult() {
  pending?.abort();
  pending = null;
  el('submit').disabled = false;
  el('answer').hidden = el('patches').hidden = true;
  el('empty').hidden = false;
  el('score').hidden = true;
  status('');
}

/** 切换查询方向，只显示当前模式的输入区。 */
function switchMode(next) {
  clearResult();
  mode = next;
  for (const key of ['text', 'image']) {
    el(key + 'Pane').hidden = key !== mode;
    el(key + 'Tab').setAttribute('aria-pressed', key === mode);
  }
}

/** 释放旧预览地址，检查新图片的大小并显示预览。 */
function selectImage(file) {
  clearResult();
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  selectedImage = null;
  el('preview').hidden = true;
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) return status('请选择一张 8 MB 以内的图片。', true);
  previewURL = URL.createObjectURL(file);
  selectedImage = file;
  el('preview').src = previewURL;
  el('preview').hidden = false;
}

/** 读取指定图库图片并自动提交图片找说明请求。 */
async function useGallery(index) {
  switchMode('image');
  el('upload').value = '';
  selectImage(null);
  if (!gallery[index]) return status('图库尚未加载，请稍后重试。', true);
  const request = pending = new AbortController();
  try {
    const response = await fetch(gallery[index].image, {signal:request.signal});
    if (!response.ok) throw Error();
    const blob = await response.blob();
    if (pending !== request) return;
    selectImage(blob);
    el('form').scrollIntoView({block:'nearest'});
    el('form').requestSubmit();
  } catch (err) {
    if (request === pending) status('无法读取示例图片。', true);
  }
}

/** 按原始下标加载候选图片，生成可点击的图库卡片。 */
async function showGallery() {
  const response = await fetch('/gallery');
  if (!response.ok) throw Error();
  gallery = await response.json();
  gallery.forEach((row, index) => {
    const card = document.createElement('button');
    const img = new Image();
    img.src = row.image;
    img.alt = '';
    card.append(img, 'G' + index + ' · ' + row.title);
    card.onclick = () => useGallery(index);
    el('gallery').append(card);
  });
}

/** 直接展示最高分新闻，图片查询沿用输入区的照片预览。 */
function showResult(result) {
  const isText = mode === 'text';
  el('matched').hidden = !isText;
  if (isText) {
    el('matched').src = result.image;
    el('matched').alt = result.caption;
  }
  el('record').textContent = 'G' + result.index + (isText ? ' · 匹配图片' : ' · 匹配说明');
  el('headline').textContent = result.headline;
  el('caption').textContent = result.caption;
  el('score').textContent = '余弦相似度 ' + result.score.toFixed(5);
  el('score').hidden = false;
  el('flow').textContent = isText
    ? '文本编码器 → 512 维向量 → 比较图库向量 → 最高分图片'
    : '图像编码器 → 512 维向量 → 比较文本向量 → 最高分说明';
  el('empty').hidden = true;
  el('answer').hidden = false;
}

/** 同步放大两张对照图中的同一块，并更新编号和像素坐标。 */
function selectPatch(index) {
  const x = index % 7, y = Math.floor(index / 7);
  for (const id of ['correct','wrong']) {
    const mosaic = el(id);
    mosaic.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
    mosaic.children[index].setAttribute('aria-pressed', 'true');
  }
  for (const id of ['zoomCorrect','zoomWrong']) {
    el(id).style.backgroundPosition = (x / 6 * 100) + '% ' + (y / 6 * 100) + '%';
  }
  el('blockId').textContent = 'Patch ' + index + ' · Token ' + (index + 1);
  el('blockPos').textContent = '第 ' + (y + 1) + ' 行 · 第 ' + (x + 1) + ' 列';
  el('pixelRange').textContent = '正确块坐标　x ' + (32*x) + '–' + (32*x+31) + '　y ' + (32*y) + '–' + (32*y+31);
}

/** 为切块图创建 7×7 个可点击并支持方向键选择的按钮。 */
function initMosaic(id, label) {
  for (let i = 0; i < 49; ++i) {
    const cell = document.createElement('button');
    cell.setAttribute('aria-label', label + ' · Patch ' + i);
    cell.setAttribute('aria-pressed', 'false');
    cell.tabIndex = i === 24 ? 0 : -1;
    cell.onclick = () => {
      el(id).querySelector('[tabindex="0"]').tabIndex = -1;
      cell.tabIndex = 0;
      selectPatch(i);
    };
    cell.onkeydown = event => {
      const step = {ArrowLeft:-1, ArrowRight:1, ArrowDown:7, ArrowUp:-7}[event.key];
      if (!step) return;
      event.preventDefault();
      const next = el(id).children[i + step];
      if (next) { next.click(); next.focus(); }
    };
    el(id).append(cell);
  }
}

/** 显示两种切块重建图，并选中中心块。 */
function showPatches(data) {
  el('source').textContent = mode === 'text' ? '来源 · 匹配图片 G' + data.index : '来源 · 当前查询图片';
  el('correct').style.backgroundImage = el('zoomCorrect').style.backgroundImage = 'url(' + data.patches.correct + ')';
  el('wrong').style.backgroundImage = el('zoomWrong').style.backgroundImage = 'url(' + data.patches.wrong + ')';
  selectPatch(24);
  el('patches').hidden = false;
}

/** 按查询方向提交文字或图片，只展示最近一次请求的结果。 */
el('form').onsubmit = async event => {
  event.preventDefault();
  clearResult();
  const isText = mode === 'text';
  const body = isText ? el('query').value.trim() : selectedImage;
  if (!body) return status(isText ? '请先输入英文描述。' : '请先选择查询图片。', true);
  const request = pending = new AbortController();
  el('submit').disabled = true;
  status('正在编码并比较 10 个候选项…');
  try {
    const response = await fetch('/search/' + mode, {
      method:'POST', body, signal:request.signal,
      headers:{'Content-Type':isText ? 'text/plain' : 'application/octet-stream'}
    });
    const data = await response.json();
    if (request !== pending) return;
    if (!response.ok) throw Error(data.error);
    showResult(data);
    showPatches(data);
    status('检索完成，已显示最高分结果。');
  } catch (err) {
    if (request === pending) status(err.message || '检索失败，请检查本地服务。', true);
  } finally {
    if (request === pending) {
      pending = null;
      el('submit').disabled = false;
    }
  }
};

el('textTab').onclick = () => switchMode('text');
el('imageTab').onclick = () => switchMode('image');
el('query').oninput = clearResult;
el('example').onclick = () => {
  el('query').value = example;
  el('form').requestSubmit();
};
el('sample').onclick = () => useGallery(9);
el('upload').onchange = () => selectImage(el('upload').files[0]);
initMosaic('correct', '正确切块');
initMosaic('wrong', '省略转置');
showGallery().catch(() => { el('gallery').textContent = '图库加载失败，请刷新页面。'; });
el('example').click();
