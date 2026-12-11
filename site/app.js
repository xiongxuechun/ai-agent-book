/* ==========================================================================
   图解 AI Agent · Interactive Engineering Reader Engine
   Zero external runtime dependencies; works offline via file:// and GitHub Pages
   ========================================================================== */

(function () {
  const BOOK = window.BOOK_DATA;
  if (!BOOK || !BOOK.sections) return;

  const ICONS = {
    copy: '<svg class="ico ico-sm" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    check: '<svg class="ico ico-sm" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
    wrap: '<svg class="ico ico-sm" viewBox="0 0 24 24"><path d="M3 6h18"/><path d="M3 12h15a3 3 0 1 1 0 6h-4"/><polyline points="16 16 14 18 16 20"/><path d="M3 18h7"/></svg>',
    zoom: '<svg class="ico ico-sm" viewBox="0 0 24 24"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>',
    grid: '<svg class="ico ico-sm" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>',
    code: '<svg class="ico ico-sm" viewBox="0 0 24 24"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>',
    notebook: '<svg class="ico ico-sm" viewBox="0 0 24 24"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    ext: '<svg class="ico ico-sm" viewBox="0 0 24 24"><path d="M7 17L17 7"/><path d="M7 7h10v10"/></svg>',
    info: '<svg class="ico ico-sm" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
  };

  const state = {
    chapterIdx: 0,
    mode: localStorage.getItem("agai_mode") || "zh",                // zh | bilingual | parallel | en
    theme: localStorage.getItem("agai_theme3") || "paper",          // paper | light | dark
    codeTheme: localStorage.getItem("agai_code_theme") || "dark",   // dark | adaptive
    width: localStorage.getItem("agai_width") || "standard",        // standard | wide
    font: localStorage.getItem("agai_font2") || "sans",             // sans | serif
    fontSize: parseFloat(localStorage.getItem("agai_fsize2") || "16.5"),
    wrapCode: localStorage.getItem("agai_wrap") === "1",
    sidebarOpen: window.innerWidth > 860,
    wbTabIdx: 0,
    lbFigures: [],
    lbIndex: 0,
  };

  const els = {
    spineNav: document.getElementById("spine-nav"),
    pageContent: document.getElementById("book-page"),
    outlineList: document.getElementById("outline-list"),
    topChapTitle: document.getElementById("top-chap-title"),
    progressBar: document.getElementById("progress-bar"),
    settingsPopover: document.getElementById("settings-popover"),
    fsizeVal: document.getElementById("fsize-val"),
    lbBackdrop: document.getElementById("lb-backdrop"),
    lbImg: document.getElementById("lb-img"),
    lbStage: document.getElementById("lb-stage"),
    lbCapZh: document.getElementById("lb-cap-zh"),
    lbCapEn: document.getElementById("lb-cap-en"),
    lbCounter: document.getElementById("lb-counter"),
    searchBackdrop: document.getElementById("search-backdrop"),
    searchInput: document.getElementById("search-input"),
    searchResults: document.getElementById("search-results"),
    atlasBackdrop: document.getElementById("atlas-backdrop"),
    atlasGrid: document.getElementById("atlas-grid"),
    atlasTitle: document.getElementById("atlas-title"),
    glossaryBackdrop: document.getElementById("glossary-backdrop"),
    glossaryBody: document.getElementById("glossary-body"),
  };

  function applyPreferences() {
    document.documentElement.setAttribute("data-theme", state.theme);
    document.documentElement.setAttribute("data-code-theme", state.codeTheme);
    document.documentElement.setAttribute("data-width", state.width);
    document.documentElement.setAttribute("data-font", state.font);
    document.documentElement.style.setProperty("--prose-size", state.fontSize + "px");
    if (els.fsizeVal) els.fsizeVal.textContent = state.fontSize + "px";

    document.body.classList.remove("mode-zh", "mode-bilingual", "mode-parallel", "mode-en");
    document.body.classList.add("mode-" + state.mode);
    document.body.classList.toggle("sidebar-collapsed", !state.sidebarOpen);

    const bindActive = (attr, val) => {
      document.querySelectorAll(`[${attr}]`).forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute(attr) === val);
      });
    };
    bindActive("data-set-mode", state.mode);
    bindActive("data-set-theme", state.theme);
    bindActive("data-set-code-theme", state.codeTheme);
    bindActive("data-set-width", state.width);
    bindActive("data-set-font", state.font);
  }

  function buildLeftSpine() {
    const isEn = state.mode === "en";
    let html = `
      <div class="spine-header">
        <div class="spine-kicker">AI AGENT MONOGRAPH</div>
        <div class="spine-header-title">${isEn ? BOOK.book_title_en : BOOK.book_title_zh}</div>
        <div class="spine-header-sub">${isEn ? "System Architecture &amp; Annotated TinyAgent" : "系统原理 · 架构图解 · TinyAgent 代码实现"}</div>
      </div>
    `;
    let lastPart = "";
    BOOK.sections.forEach((sec, idx) => {
      const partName = isEn ? sec.part_en : sec.part_zh;
      if (partName && partName !== lastPart && sec.chapter_num) {
        lastPart = partName;
        html += `<div class="part-header">${partName}</div>`;
      } else if (idx === 0) {
        html += `<div class="part-header">${isEn ? "Frontmatter" : "前言与导读"}</div>`;
      } else if (sec.slug === "11-afterword") {
        html += `<div class="part-header">${isEn ? "Backmatter" : "结语"}</div>`;
      }
      const numBadge = sec.chapter_num
        ? String(sec.chapter_num).padStart(2, "0")
        : idx === 0
        ? (isEn ? "00" : "序")
        : (isEn ? "11" : "跋");
      const navTitle = isEn ? sec.title_en : sec.title_zh;
      html += `
        <a class="chap-nav-item ${idx === state.chapterIdx ? "active" : ""}" data-chap-idx="${idx}" href="#${sec.slug}">
          <span class="chap-nav-num">${numBadge}</span>
          <span class="chap-nav-title">${navTitle}</span>
        </a>
      `;
    });
    els.spineNav.innerHTML = html;
    els.spineNav.querySelectorAll("[data-chap-idx]").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        const idx = parseInt(a.getAttribute("data-chap-idx"), 10);
        loadChapter(idx, true);
        if (window.innerWidth <= 860) {
          state.sidebarOpen = false;
          applyPreferences();
        }
      });
    });
  }

  function renderCodeBlock(b) {
    const langLabel = b.is_tree ? "structure" : (b.lang || "python").toLowerCase();
    const linesMeta = !b.is_tree && b.lines >= 6 ? `<span class="code-meta-lines">${b.lines} lines</span>` : "";
    const wrapCls = state.wrapCode ? " wrap-lines" : "";
    return `
      <div class="b-row b-code" id="${b.anchor}">
        <div class="code-frame${b.is_tree ? " is-tree" : ""}${wrapCls}">
          <div class="code-bar">
            <div class="code-bar-left">
              <span class="code-lang-tag">${langLabel}</span>
              ${linesMeta}
            </div>
            <div class="code-bar-actions">
              <button class="code-tool-btn" data-toggle-wrap title="切换代码自动换行">${ICONS.wrap}</button>
              <button class="code-tool-btn" data-copy-id="${b.id}">${ICONS.copy}<span>复制</span></button>
            </div>
          </div>
          <pre class="pygments-pre b-zh"><code>${b.hi_zh}</code></pre>
          <pre class="pygments-pre b-en"><code>${b.hi_en}</code></pre>
        </div>
      </div>`;
  }

  function renderFigureBlock(b) {
    const figIdx = state.lbFigures.length;
    state.lbFigures.push(b);
    return `
      <figure class="b-row b-figure" id="${b.anchor}">
        <div class="figure-frame">
          <div class="figure-stage" data-fig-idx="${figIdx}">
            <img src="assets/${b.image}" alt="${b.plain_zh.replace(/"/g, "&quot;")}" loading="lazy">
            <span class="figure-zoom-btn">${ICONS.zoom}<span>高清原图</span></span>
          </div>
          <figcaption class="figure-caption">
            <div class="b-zh">${b.cap_zh}</div>
            <div class="b-en">${b.cap_en}</div>
          </figcaption>
        </div>
      </figure>`;
  }

  function renderInnerBlock(b) {
    if (b.type === "paragraph") {
      return `
        <div class="b-row b-paragraph b-translatable" id="${b.anchor}">
          <div class="b-zh"><p>${b.zh}</p></div>
          <div class="b-en"><p>${b.en}</p></div>
        </div>`;
    }
    if (b.type === "code") return renderCodeBlock(b);
    if (b.type === "list") {
      return `
        <div class="b-row b-list b-translatable" id="${b.anchor}">
          <div class="b-zh">${b.zh}</div>
          <div class="b-en">${b.en}</div>
        </div>`;
    }
    if (b.type === "figure") return renderFigureBlock(b);
    return "";
  }

  function renderBlock(b, idx) {
    if (idx === 0 && b.type === "heading" && b.level === 1) return "";

    switch (b.type) {
      case "heading": {
        const tag = "h" + Math.min(Math.max(b.level, 2), 4);
        return `
          <div class="b-row b-heading b-translatable" id="${b.anchor}" data-outline-lvl="${b.level}">
            <div class="b-zh"><${tag}>${b.zh}</${tag}></div>
            <div class="b-en"><${tag}>${b.en}</${tag}></div>
          </div>`;
      }
      case "paragraph":
        return `
          <div class="b-row b-paragraph b-translatable" id="${b.anchor}">
            <div class="b-zh"><p>${b.zh}</p></div>
            <div class="b-en"><p>${b.en}</p></div>
          </div>`;
      case "code":
        return renderCodeBlock(b);
      case "figure":
        return renderFigureBlock(b);
      case "list":
        return `
          <div class="b-row b-list b-translatable" id="${b.anchor}">
            <div class="b-zh">${b.zh}</div>
            <div class="b-en">${b.en}</div>
          </div>`;
      case "deflist":
        return `
          <div class="b-row b-deflist b-translatable" id="${b.anchor}">
            <div class="b-zh">${b.zh}</div>
            <div class="b-en">${b.en}</div>
          </div>`;
      case "table":
        return `
          <div class="b-row b-table" id="${b.anchor}">
            <div class="b-zh">${b.zh}</div>
            <div class="b-en">${b.en}</div>
          </div>`;
      case "blockquote":
        return `
          <div class="b-row b-blockquote b-translatable" id="${b.anchor}">
            <div class="b-zh">${b.zh}</div>
            <div class="b-en">${b.en}</div>
          </div>`;
      case "callout":
      case "sidebar": {
        const cls = b.type === "sidebar" ? "sidebar-box" : "callout-box";
        const inner = (b.blocks || []).map(renderInnerBlock).join("");
        return `
          <aside class="b-row ${cls}" id="${b.anchor}">
            <div class="box-title">
              ${ICONS.info}
              <span class="b-zh">${b.title_zh}</span>
              <span class="b-en">${b.title_en}</span>
            </div>
            ${inner}
          </aside>`;
      }
      case "footnotes":
        return `
          <section class="b-row footnotes-wrap" id="${b.anchor}">
            <div class="b-zh">${b.zh}</div>
            <div class="b-en">${b.en}</div>
          </section>`;
      default:
        return "";
    }
  }

  function renderCompanionWorkbench(sec) {
    const pys = (sec.companion && sec.companion.python_modules) || [];
    const nbs = (sec.companion && sec.companion.notebooks) || [];
    if (!pys.length && !nbs.length) return "";

    const tabs = [];
    pys.forEach((m) => {
      tabs.push({ kind: "py", icon: ICONS.code, label: m.filename, data: m, idx: tabs.length });
    });
    nbs.forEach((nb) => {
      tabs.push({ kind: "nb", icon: ICONS.notebook, label: nb.filename, data: nb, idx: tabs.length });
    });

    if (state.wbTabIdx >= tabs.length) state.wbTabIdx = 0;
    const active = tabs[state.wbTabIdx];
    const wrapCls = state.wrapCode ? " wrap-lines" : "";

    const tabBtns = tabs
      .map(
        (t) =>
          `<button class="wb-tab ${t.idx === state.wbTabIdx ? "active" : ""}" data-wb-idx="${t.idx}">${t.icon}<span>${t.label}</span></button>`
      )
      .join("");

    let panelBody = "";
    if (active.kind === "py") {
      const m = active.data;
      const ghLink = m.github_url
        ? `<a class="nav-btn bordered" href="${m.github_url}" target="_blank" rel="noopener" style="border-bottom:1px solid var(--border-1);"><span>本仓源码</span>${ICONS.ext}</a>`
        : "";
      panelBody = `
        <div class="wb-toolbar">
          <span>TinyAgent 中文注释源码 · <code>${m.rel_path}</code></span>
          <div style="display:flex;gap:6px;align-items:center;">
            ${ghLink}
            <button class="nav-btn bordered" data-copy-raw-zh="${encodeURIComponent(m.raw_zh)}" data-copy-raw-en="${encodeURIComponent(m.raw_en)}">${ICONS.copy}<span>复制源码</span></button>
          </div>
        </div>
        <div class="code-frame${wrapCls}">
          <div class="code-bar">
            <div class="code-bar-left">
              <span class="code-lang-tag">${m.filename}</span>
              <span class="code-meta-lines">${m.lines} lines</span>
            </div>
            <div class="code-bar-actions">
              <button class="code-tool-btn" data-toggle-wrap title="切换代码自动换行">${ICONS.wrap}</button>
              <button class="code-tool-btn" data-copy-raw-zh="${encodeURIComponent(m.raw_zh)}" data-copy-raw-en="${encodeURIComponent(m.raw_en)}">${ICONS.copy}<span>复制</span></button>
            </div>
          </div>
          <pre class="pygments-pre b-zh"><code>${m.hi_zh}</code></pre>
          <pre class="pygments-pre b-en"><code>${m.hi_en}</code></pre>
        </div>`;
    } else {
      const nb = active.data;
      let codeIdx = 0;
      const cellsHtml = nb.cells
        .map((c) => {
          if (c.type === "markdown") {
            return `
              <div class="nb-cell nb-md-cell b-row b-translatable">
                <div class="b-zh">${c.html_zh}</div>
                <div class="b-en">${c.html_en}</div>
              </div>`;
          } else {
            codeIdx += 1;
            return `
              <div class="nb-cell nb-code-cell">
                <div class="code-frame${wrapCls}">
                  <div class="code-bar">
                    <div class="code-bar-left">
                      <span class="code-lang-tag">In [${codeIdx}]</span>
                      <span class="code-meta-lines">python</span>
                    </div>
                    <div class="code-bar-actions">
                      <button class="code-tool-btn" data-toggle-wrap title="切换代码自动换行">${ICONS.wrap}</button>
                      <button class="code-tool-btn" data-copy-raw-zh="${encodeURIComponent(c.raw_zh)}" data-copy-raw-en="${encodeURIComponent(c.raw_en)}">${ICONS.copy}<span>复制</span></button>
                    </div>
                  </div>
                  <pre class="pygments-pre b-zh"><code>${c.hi_zh}</code></pre>
                  <pre class="pygments-pre b-en"><code>${c.hi_en}</code></pre>
                </div>
              </div>`;
          }
        })
        .join("");

      const nbGhLink = nb.github_url
        ? `<a class="nav-btn bordered" href="${nb.github_url}" target="_blank" rel="noopener" style="border-bottom:1px solid var(--border-1);"><span>本仓 Notebook</span>${ICONS.ext}</a>`
        : "";
      panelBody = `
        <div class="wb-toolbar">
          <span>中文实验 Notebook · <code>${nb.rel_path}</code></span>
          <div style="display:flex;gap:6px;align-items:center;">
            ${nbGhLink}
            <a class="nav-btn bordered" href="${nb.colab_url}" target="_blank" rel="noopener" style="border-bottom:1px solid var(--border-1);"><span>在 Colab 中运行</span>${ICONS.ext}</a>
          </div>
        </div>
        ${cellsHtml}`;
    }

    return `
      <section class="companion-workbench" id="companion-workbench">
        <div class="wb-header">
          <h2>配套源码与实验 Notebook</h2>
          <span class="wb-count">${pys.length ? pys.length + " 个模块 · " : ""}${nbs.length} 个 Notebook</span>
        </div>
        <div class="wb-tabs">${tabBtns}</div>
        <div class="wb-body">${panelBody}</div>
      </section>`;
  }

  function loadChapter(idx, scrollTop = true, targetAnchor = null) {
    if (idx < 0 || idx >= BOOK.sections.length) return;
    state.chapterIdx = idx;
    state.wbTabIdx = 0;
    state.lbFigures = [];

    const sec = BOOK.sections[idx];
    history.replaceState(null, "", "#" + sec.slug);

    const isEn = state.mode === "en";
    const lblZh = sec.label_zh ? sec.label_zh + " " : "";
    const lblEn = sec.label_en ? sec.label_en + " " : "";
    els.topChapTitle.textContent = isEn ? lblEn + sec.title_en : lblZh + sec.title_zh;
    els.spineNav.querySelectorAll("[data-chap-idx]").forEach((el) => {
      el.classList.toggle("active", parseInt(el.getAttribute("data-chap-idx"), 10) === idx);
    });

    const hasComp =
      (sec.companion.python_modules && sec.companion.python_modules.length) ||
      (sec.companion.notebooks && sec.companion.notebooks.length);

    const mastheadBtns = [];
    if (sec.figure_count > 0) {
      mastheadBtns.push(
        `<button class="masthead-link" id="btn-open-atlas">${ICONS.grid}<span>本章图谱 (${sec.figure_count})</span></button>`
      );
    }
    if (hasComp) {
      mastheadBtns.push(
        `<a class="masthead-link" href="#companion-workbench">${ICONS.code}<span>TinyAgent 配套代码</span></a>`
      );
    }

    const blocksHtml = sec.blocks.map((b, i) => renderBlock(b, i)).join("\n");
    const compHtml = renderCompanionWorkbench(sec);

    const prevSec = idx > 0 ? BOOK.sections[idx - 1] : null;
    const nextSec = idx < BOOK.sections.length - 1 ? BOOK.sections[idx + 1] : null;
    const pagerHtml = `
      <nav class="chapter-pager">
        ${
          prevSec
            ? `<div class="pager-card prev" data-goto-chap="${idx - 1}">
                 <div class="pager-dir">上一章</div>
                 <div class="pager-title">${prevSec.label_zh ? prevSec.label_zh + " " : ""}${prevSec.title_zh}</div>
               </div>`
            : `<div></div>`
        }
        ${
          nextSec
            ? `<div class="pager-card next" data-goto-chap="${idx + 1}">
                 <div class="pager-dir">下一章</div>
                 <div class="pager-title">${nextSec.label_zh ? nextSec.label_zh + " " : ""}${nextSec.title_zh}</div>
               </div>`
            : `<div></div>`
        }
      </nav>
      <footer class="chapter-colophon">
        <span>《图解 AI Agent》系统原理拆解与中文注释代码库 · <a href="https://github.com/xiongxuechun/ai-agent-book" target="_blank" rel="noopener">ai-agent-book</a></span>
        <span>参考与致谢：原书框架与图解源自 <em>An Illustrated Guide to AI Agents</em>（Maarten Grootendorst &amp; Jay Alammar）</span>
      </footer>`;

    const eyebrowText = [sec.part_zh, sec.label_zh].filter(Boolean).join("  ·  ");

    els.pageContent.innerHTML = `
      <header class="chapter-masthead">
        <div class="masthead-top">
          <span class="masthead-part">${eyebrowText || "导读"}</span>
          <div class="masthead-meta-links">${mastheadBtns.join("")}</div>
        </div>
        <h1 class="masthead-title-zh">${sec.title_zh}</h1>
        <div class="masthead-title-en">${lblEn}${sec.title_en}</div>
      </header>
      <article class="chapter-body">
        ${blocksHtml}
      </article>
      ${compHtml}
      ${pagerHtml}
    `;

    bindChapterInteractions(sec);
    buildRightOutline(sec);

    if (targetAnchor) {
      const targetEl = document.getElementById(targetAnchor);
      if (targetEl) {
        targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
        targetEl.classList.add("flash-highlight");
        setTimeout(() => targetEl.classList.remove("flash-highlight"), 2200);
        return;
      }
    }
    if (scrollTop) window.scrollTo({ top: 0, behavior: "instant" });
  }

  function flashCopyBtn(btn) {
    const origHtml = btn.innerHTML;
    btn.classList.add("copied");
    btn.innerHTML = `${ICONS.check}<span>已复制</span>`;
    setTimeout(() => {
      btn.classList.remove("copied");
      btn.innerHTML = origHtml;
    }, 1400);
  }

  function bindChapterInteractions(sec) {
    const rawById = {};
    sec.blocks.forEach((b) => {
      if (b.type === "code") rawById[b.id] = b;
      if (b.blocks) {
        b.blocks.forEach((ib) => {
          if (ib.type === "code") rawById[ib.id] = ib;
        });
      }
    });

    els.pageContent.querySelectorAll("[data-copy-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const b = rawById[btn.getAttribute("data-copy-id")];
        if (!b) return;
        const txt = state.mode === "en" ? b.raw_en : b.raw_zh;
        navigator.clipboard.writeText(txt).then(() => flashCopyBtn(btn));
      });
    });

    els.pageContent.querySelectorAll("[data-copy-raw-zh]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const attr = state.mode === "en" ? "data-copy-raw-en" : "data-copy-raw-zh";
        const txt = decodeURIComponent(btn.getAttribute(attr));
        navigator.clipboard.writeText(txt).then(() => flashCopyBtn(btn));
      });
    });

    els.pageContent.querySelectorAll("[data-toggle-wrap]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.wrapCode = !state.wrapCode;
        localStorage.setItem("agai_wrap", state.wrapCode ? "1" : "0");
        document.querySelectorAll(".code-frame").forEach((cf) => {
          cf.classList.toggle("wrap-lines", state.wrapCode);
        });
      });
    });

    els.pageContent.querySelectorAll("[data-fig-idx]").forEach((wrap) => {
      wrap.addEventListener("click", () => {
        openLightbox(parseInt(wrap.getAttribute("data-fig-idx"), 10));
      });
    });

    els.pageContent.querySelectorAll("[data-wb-idx]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.wbTabIdx = parseInt(tab.getAttribute("data-wb-idx"), 10);
        const wbEl = document.getElementById("companion-workbench");
        if (wbEl) {
          wbEl.outerHTML = renderCompanionWorkbench(sec);
          bindChapterInteractions(sec);
        }
      });
    });

    els.pageContent.querySelectorAll("[data-goto-chap]").forEach((card) => {
      card.addEventListener("click", () => {
        loadChapter(parseInt(card.getAttribute("data-goto-chap"), 10), true);
      });
    });

    const atlasBtn = document.getElementById("btn-open-atlas");
    if (atlasBtn) {
      atlasBtn.addEventListener("click", () => openAtlas(sec));
    }
  }

  function buildRightOutline(sec) {
    const headings = sec.blocks.filter((b, i) => i > 0 && b.type === "heading" && (b.level === 2 || b.level === 3));
    const isEn = state.mode === "en";
    let html = `<div class="outline-header">${isEn ? "On this page" : "本页目录"}</div>`;
    headings.forEach((h) => {
      const label = isEn ? h.plain_en : h.plain_zh;
      html += `<a class="outline-link lvl-${h.level}" href="#${h.anchor}" data-spy-id="${h.anchor}">${label}</a>`;
    });
    if ((sec.companion.python_modules && sec.companion.python_modules.length) || (sec.companion.notebooks && sec.companion.notebooks.length)) {
      html += `<a class="outline-link lvl-2" href="#companion-workbench" data-spy-id="companion-workbench">${isEn ? "Companion Code" : "配套源码与 Notebook"}</a>`;
    }
    els.outlineList.innerHTML = html;
  }

  function openLightbox(figIdx) {
    if (!state.lbFigures.length) return;
    state.lbIndex = (figIdx + state.lbFigures.length) % state.lbFigures.length;
    const f = state.lbFigures[state.lbIndex];
    els.lbStage.classList.remove("zoomed");
    els.lbImg.src = "assets/" + f.image;
    els.lbCapZh.innerHTML = f.cap_zh;
    els.lbCapEn.innerHTML = f.cap_en;
    els.lbCounter.textContent = `${state.lbIndex + 1} / ${state.lbFigures.length}  ·  ${f.image}`;
    els.lbBackdrop.classList.add("open");
  }

  function openAtlas(sec) {
    els.atlasTitle.textContent = `${sec.title_zh} · 本章图解索引 (${state.lbFigures.length})`;
    els.atlasGrid.innerHTML = state.lbFigures
      .map(
        (f, i) => `
        <div class="atlas-card" data-atlas-idx="${i}">
          <div class="atlas-thumb"><img src="assets/${f.image}" loading="lazy" alt=""></div>
          <div class="atlas-cap">${f.cap_zh}</div>
        </div>`
      )
      .join("");
    els.atlasGrid.querySelectorAll("[data-atlas-idx]").forEach((card) => {
      card.addEventListener("click", () => {
        const i = parseInt(card.getAttribute("data-atlas-idx"), 10);
        els.atlasBackdrop.classList.remove("open");
        openLightbox(i);
      });
    });
    els.atlasBackdrop.classList.add("open");
  }

  function runSearch(q) {
    const query = q.trim().toLowerCase();
    if (!query) {
      els.searchResults.innerHTML = `<div style="padding:24px;color:var(--ink-3);text-align:center;font-size:13px;">输入中英文术语、算法或章节关键词检索（如 <code>Agent Harness</code>、<code>GRPO</code>、<code>KV Cache</code>、<code>MCP</code>、<code>SWE-bench</code>）</div>`;
      return;
    }
    const hits = [];
    for (let sIdx = 0; sIdx < BOOK.search_index.length; sIdx++) {
      const item = BOOK.search_index[sIdx];
      const hay = (item.zh + " " + item.en).toLowerCase();
      if (hay.indexOf(query) !== -1) {
        hits.push(item);
        if (hits.length >= 40) break;
      }
    }
    if (!hits.length) {
      els.searchResults.innerHTML = `<div style="padding:24px;color:var(--ink-3);text-align:center;font-size:13.5px;">未找到与 “${q.replace(/</g, "&lt;")}” 匹配的内容</div>`;
      return;
    }
    const escRe = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const hiRe = new RegExp(`(${escRe})`, "gi");
    els.searchResults.innerHTML = hits
      .map((h) => {
        const text = (h.zh.toLowerCase().includes(query) ? h.zh : h.zh + " · " + h.en).slice(0, 170);
        const safe = text.replace(/</g, "&lt;").replace(hiRe, "<mark>$1</mark>");
        return `
          <div class="search-hit" data-hit-chap="${h.c}" data-hit-anchor="${h.a}">
            <div class="search-hit-chap">${BOOK.sections[h.c].label_zh || ""} ${BOOK.sections[h.c].title_zh}</div>
            <div class="search-hit-snippet">${safe}</div>
          </div>`;
      })
      .join("");

    els.searchResults.querySelectorAll("[data-hit-chap]").forEach((el) => {
      el.addEventListener("click", () => {
        const c = parseInt(el.getAttribute("data-hit-chap"), 10);
        const a = el.getAttribute("data-hit-anchor");
        els.searchBackdrop.classList.remove("open");
        loadChapter(c, false, a);
      });
    });
  }

  // Global Controls
  document.getElementById("btn-toggle-sidebar").addEventListener("click", () => {
    state.sidebarOpen = !state.sidebarOpen;
    applyPreferences();
  });

  document.querySelectorAll("[data-set-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.getAttribute("data-set-mode");
      localStorage.setItem("agai_mode", state.mode);
      applyPreferences();
      buildLeftSpine();
      buildRightOutline(BOOK.sections[state.chapterIdx]);
      const sec = BOOK.sections[state.chapterIdx];
      const lbl = state.mode === "en" ? (sec.label_en ? sec.label_en + " " : "") + sec.title_en : (sec.label_zh ? sec.label_zh + " " : "") + sec.title_zh;
      els.topChapTitle.textContent = lbl;
    });
  });

  // Settings Popover toggles
  const btnSettings = document.getElementById("btn-open-settings");
  btnSettings.addEventListener("click", (e) => {
    e.stopPropagation();
    els.settingsPopover.classList.toggle("open");
  });
  document.addEventListener("click", (e) => {
    if (!els.settingsPopover.contains(e.target) && e.target !== btnSettings) {
      els.settingsPopover.classList.remove("open");
    }
  });

  document.querySelectorAll("[data-set-theme]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.theme = btn.getAttribute("data-set-theme");
      localStorage.setItem("agai_theme3", state.theme);
      applyPreferences();
    });
  });

  document.querySelectorAll("[data-set-code-theme]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.codeTheme = btn.getAttribute("data-set-code-theme");
      localStorage.setItem("agai_code_theme", state.codeTheme);
      applyPreferences();
    });
  });

  document.querySelectorAll("[data-set-width]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.width = btn.getAttribute("data-set-width");
      localStorage.setItem("agai_width", state.width);
      applyPreferences();
    });
  });

  document.querySelectorAll("[data-set-font]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.font = btn.getAttribute("data-set-font");
      localStorage.setItem("agai_font2", state.font);
      applyPreferences();
    });
  });

  document.getElementById("btn-font-dec").addEventListener("click", () => {
    state.fontSize = Math.max(14.5, state.fontSize - 0.5);
    localStorage.setItem("agai_fsize2", String(state.fontSize));
    applyPreferences();
  });

  document.getElementById("btn-font-inc").addEventListener("click", () => {
    state.fontSize = Math.min(20.5, state.fontSize + 0.5);
    localStorage.setItem("agai_fsize2", String(state.fontSize));
    applyPreferences();
  });

  document.getElementById("btn-open-glossary").addEventListener("click", () => {
    if (!els.glossaryBody.dataset.loaded) {
      els.glossaryBody.innerHTML = BOOK.glossary_html || "";
      els.glossaryBody.dataset.loaded = "1";
    }
    els.glossaryBackdrop.classList.add("open");
  });
  document.getElementById("glossary-close").addEventListener("click", () => {
    els.glossaryBackdrop.classList.remove("open");
  });

  document.getElementById("btn-open-search").addEventListener("click", () => {
    els.searchBackdrop.classList.add("open");
    els.searchInput.focus();
    runSearch(els.searchInput.value);
  });

  els.searchInput.addEventListener("input", (e) => runSearch(e.target.value));

  els.lbImg.addEventListener("click", () => els.lbStage.classList.toggle("zoomed"));
  document.getElementById("lb-prev").addEventListener("click", () => openLightbox(state.lbIndex - 1));
  document.getElementById("lb-next").addEventListener("click", () => openLightbox(state.lbIndex + 1));
  document.getElementById("lb-close").addEventListener("click", () => els.lbBackdrop.classList.remove("open"));
  document.getElementById("atlas-close").addEventListener("click", () => els.atlasBackdrop.classList.remove("open"));

  [els.lbBackdrop, els.searchBackdrop, els.atlasBackdrop, els.glossaryBackdrop].forEach((bd) => {
    bd.addEventListener("click", (e) => {
      if (e.target === bd) bd.classList.remove("open");
    });
  });

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      els.searchBackdrop.classList.add("open");
      els.searchInput.focus();
      runSearch(els.searchInput.value);
      return;
    }
    if (e.key === "Escape") {
      els.lbBackdrop.classList.remove("open");
      els.searchBackdrop.classList.remove("open");
      els.atlasBackdrop.classList.remove("open");
      els.glossaryBackdrop.classList.remove("open");
      els.settingsPopover.classList.remove("open");
      return;
    }
    if (els.lbBackdrop.classList.contains("open")) {
      if (e.key === "ArrowLeft") openLightbox(state.lbIndex - 1);
      if (e.key === "ArrowRight") openLightbox(state.lbIndex + 1);
    }
  });

  window.addEventListener(
    "scroll",
    () => {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
      els.progressBar.style.width = pct.toFixed(1) + "%";

      const spyLinks = els.outlineList.querySelectorAll("[data-spy-id]");
      let activeId = null;
      spyLinks.forEach((lnk) => {
        const id = lnk.getAttribute("data-spy-id");
        const target = document.getElementById(id);
        if (target && target.getBoundingClientRect().top <= 115) {
          activeId = id;
        }
      });
      spyLinks.forEach((lnk) => {
        lnk.classList.toggle("active", lnk.getAttribute("data-spy-id") === activeId);
      });
    },
    { passive: true }
  );

  applyPreferences();
  buildLeftSpine();

  const hash = (location.hash || "").replace(/^#/, "");
  const initialIdx = BOOK.sections.findIndex((s) => s.slug === hash);
  loadChapter(initialIdx >= 0 ? initialIdx : 1, false);
})();
