/* demo/public/theme-switcher.js
   1) 双主题切换：紫气东来（默认）⇄ 黑蓝极客。
      Chainlit 只有一个 custom_css 槽位，这里用 JS 换掉样式表链接的
      href；选择存 localStorage，刷新/重开都记得。
   2) 顶栏右侧的「说明」按钮替换成版本号徽章（VERSION 常量）。 */
(function () {
  var THEMES = {
    purple: { file: '/public/custom.css',     label: '紫气东来' },
    blue:   { file: '/public/theme-blue.css', label: '黑蓝极客' }
  };
  var DEFAULT = 'purple';
  var KEY = 'jx-theme';
  var VERSION = 'v0.9.0';   // 部署（docker-compose）完成后升 v1.0.0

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

  /* 顶栏「说明」按钮 → 版本号徽章（span，不可点击） */
  function patchHeader() {
    var rb = document.getElementById('readme-button');
    if (!rb) return;
    var badge = document.createElement('span');
    badge.id = 'jx-version-badge';
    badge.textContent = VERSION;
    badge.style.cssText =
      'display:inline-flex;align-items:center;font-size:12px;' +
      'font-family:ui-monospace,Consolas,monospace;color:#94A3B8;' +
      'padding:3px 10px;border:1px solid rgba(148,163,184,.25);' +
      'border-radius:999px;user-select:none;margin-right:4px;';
    rb.parentNode.replaceChild(badge, rb);
  }

  function mount() {
    patchHeader();
    if (!document.getElementById('jx-theme-toggle')) {
      var btn = document.createElement('button');
      btn.id = 'jx-theme-toggle';
      btn.style.cssText =
        'position:fixed;right:18px;bottom:18px;z-index:9999;' +
        'padding:6px 14px;border-radius:999px;font-size:12px;cursor:pointer;' +
        'background:rgba(18,24,35,.85);color:#94A3B8;' +
        'border:1px solid rgba(148,163,184,.25);backdrop-filter:blur(6px);' +
        'font-family:Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif;';
      btn.onclick = toggle;
      document.body.appendChild(btn);
    }
    apply(currentTheme());
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mount);
  } else {
    mount();
  }
  // Chainlit 是 SPA，主题 link 和顶栏按钮可能晚于本脚本注入——轮询几秒兜底
  var tries = 0;
  var timer = setInterval(function () {
    mount();
    if (++tries > 20) clearInterval(timer);
  }, 300);
})();
