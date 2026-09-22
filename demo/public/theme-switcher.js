/* demo/public/theme-switcher.js —— 页面 UI 增强脚本（config 的 custom_js 注入）
   1) 双主题切换：紫气东来（默认）⇄ 黑蓝极客，选择存 localStorage
   2) 顶栏：隐藏「说明」按钮；正中央放横版 logo（欢迎页隐藏，进对话显示）；
      换肤/水印开关做成顶栏小药丸
   3) 版本号 vX.Y.Z：右下角纯文字（VERSION 常量）
   4) 水印右缘对齐输入框右缘（--jx-rail-right，随窗口缩放重算）
   5) 英文浏览器下把步骤头的 "Used" 改回"已使用" */
(function () {
  var THEMES = {
    purple: { file: '/public/custom.css',     label: '紫气东来' },
    blue:   { file: '/public/theme-blue.css', label: '黑蓝极客' }
  };
  var DEFAULT = 'purple';
  var KEY = 'jx-theme';
  var VERSION = 'v1.0.0';

  function currentTheme() {
    try {
      var v = localStorage.getItem(KEY);
      return (v === 'blue' || v === 'purple') ? v : DEFAULT;
    } catch (e) { return DEFAULT; }
  }

  function findThemeLink() {
    var links = document.querySelectorAll('link[rel="stylesheet"]');
    for (var i = 0; i < links.length; i++) {
      if (links[i].href.indexOf('/public/theme-blue.css') !== -1 ||
          links[i].href.indexOf('/public/custom.css') !== -1) return links[i];
    }
    return null;
  }

  function apply(theme) {
    var link = findThemeLink();
    if (link && link.href.indexOf(THEMES[theme].file) === -1) {
      link.href = THEMES[theme].file + '?v=' + Date.now();
    }
    var btn = document.getElementById('jx-theme-toggle');
    if (btn) {
      var other = theme === 'blue' ? 'purple' : 'blue';
      btn.textContent = '⇄ ' + THEMES[other].label;
      btn.title = '切换到「' + THEMES[other].label + '」';
    }
  }

  function toggle() {
    var next = currentTheme() === 'blue' ? 'purple' : 'blue';
    try { localStorage.setItem(KEY, next); } catch (e) {}
    apply(next);
  }

  /* 顶栏「说明」按钮直接隐藏；版本号放右下角纯文字（无框，不抢戏） */
  function patchHeader() {
    var rb = document.getElementById('readme-button');
    if (rb) rb.style.display = 'none';
    if (!document.getElementById('jx-version-footer')) {
      var v = document.createElement('span');
      v.id = 'jx-version-footer';
      v.textContent = VERSION;
      v.style.cssText =
        'position:fixed;right:14px;bottom:14px;z-index:9999;' +
        'font-size:11px;font-family:ui-monospace,Consolas,monospace;' +
        'color:rgba(148,163,184,.55);user-select:none;pointer-events:none;';
      document.body.appendChild(v);
    }
    var bar = document.getElementById('header');
    if (bar && !document.getElementById('jx-header-logo')) {
      var logo = document.createElement('img');
      logo.id = 'jx-header-logo';
      logo.src = '/public/logo_dark.png';
      logo.alt = 'Thunder';
      logo.style.cssText =
        'position:absolute;left:50%;top:50%;' +
        'transform:translate(-50%,-50%);height:30px;' +
        'pointer-events:none;user-select:none;';
      bar.appendChild(logo);
    }
    updateLogoVisibility();
  }

  /* 欢迎页（#welcome-screen 在）不显示顶栏 logo，进对话后再显示 */
  function updateLogoVisibility() {
    var logo = document.getElementById('jx-header-logo');
    if (!logo) return;
    var onWelcome = !!document.getElementById('welcome-screen');
    logo.style.display = onWelcome ? 'none' : '';
  }
  /* Chainlit 按浏览器语言选翻译：英文浏览器会把折叠步骤头的"已使用"
     显示成 "Used"。本项目面向中文演示，直接改回来（幂等，不会循环触发） */
  function fixUsedLabel() {
    document.querySelectorAll('.step h3 button').forEach(function (b) {
      if (b.textContent.indexOf('Used ') === 0) {
        b.textContent = b.textContent.replace(/^Used /, '已使用 ');
      }
    });
  }
  // DOM 变化时重新判断（欢迎页卸载/新会话/步骤渲染都会触发）
  var observer = new MutationObserver(function () {
    updateLogoVisibility();
    fixUsedLabel();
  });
  function startObserver() {
    if (document.body) observer.observe(document.body, { childList: true, subtree: true });
  }

  /* 顶栏右侧控件容器（版本号徽章、明暗切换所在的那个 flex 组） */
  function headerControls() {
    return document.querySelector('#header .flex.items-center.gap-1');
  }
  /* 顶栏控件统一样式：和版本号徽章同款的小药丸 */
  var PILL_STYLE =
    'display:inline-flex;align-items:center;font-size:12px;cursor:pointer;' +
    'color:#94A3B8;padding:3px 10px;background:transparent;' +
    'border:1px solid rgba(148,163,184,.25);border-radius:999px;' +
    'font-family:Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif;';
  /* ── 水印独立开关：顶栏小药丸，控制对话区闪电水印显隐 ── */
  var WM_KEY = 'jx-watermark';
  function wmOn() {
    try { return localStorage.getItem(WM_KEY) !== 'off'; }
    catch (e) { return true; }
  }
  function applyWatermark() {
    var on = wmOn();
    document.documentElement.classList.toggle('jx-hide-wm', !on);
    var btn = document.getElementById('jx-wm-toggle');
    if (btn) btn.textContent = on ? '水印 · 开' : '水印 · 关';
  }
  function mountWatermarkToggle() {
    // 注入一次性的隐藏规则（主题无关，两个主题 CSS 里的 body::after 都受控）
    if (!document.getElementById('jx-wm-style')) {
      var st = document.createElement('style');
      st.id = 'jx-wm-style';
      st.textContent = '.jx-hide-wm body::after{display:none!important}';
      document.head.appendChild(st);
    }
    var ctrl = headerControls();
    if (ctrl && !document.getElementById('jx-wm-toggle')) {
      var btn = document.createElement('button');
      btn.id = 'jx-wm-toggle';
      btn.style.cssText = PILL_STYLE;
      btn.onclick = function () {
        try { localStorage.setItem(WM_KEY, wmOn() ? 'off' : 'on'); } catch (e) {}
        applyWatermark();
      };
      ctrl.prepend(btn);   // 放在版本号徽章左边
    }
    applyWatermark();
  }

  /* 水印右边缘对齐输入框右边缘（按钮已挪进顶栏，不参与对齐） */
  function alignRail() {
    var composer = document.getElementById('message-composer');
    if (!composer) return;
    var off = Math.max(12, window.innerWidth - composer.getBoundingClientRect().right);
    document.documentElement.style.setProperty('--jx-rail-right', off + 'px');
  }

  function mount() {
    patchHeader();
    mountWatermarkToggle();
    var ctrl = headerControls();
    if (ctrl && !document.getElementById('jx-theme-toggle')) {
      var btn = document.createElement('button');
      btn.id = 'jx-theme-toggle';
      btn.style.cssText = PILL_STYLE;
      btn.onclick = toggle;
      ctrl.prepend(btn);   // 水印开关左边：换肤 → 水印 → 版本号
    }
    apply(currentTheme());
    alignRail();
  }

  window.addEventListener('resize', alignRail);

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { mount(); startObserver(); });
  } else {
    mount();
    startObserver();
  }
  // Chainlit 是 SPA，主题 link 和顶栏按钮可能晚于本脚本注入——轮询几秒兜底
  var tries = 0;
  var timer = setInterval(function () {
    mount();
    if (++tries > 20) clearInterval(timer);
  }, 300);
})();
