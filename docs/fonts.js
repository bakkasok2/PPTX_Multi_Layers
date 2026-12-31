(() => {
  "use strict";
  let loading;
  const names = ["JiniSans", "JiniSerif"];
  const ready = () => loading ??= Promise.all(names.map(async family => {
    try {
      return (await document.fonts.load('400 18px "' + family + '"', "한글 문서 2026")).length > 0;
    } catch {
      return false;
    }
  })).then(([sans, serif]) => ({ sans, serif }));

  function family(name) {
    return /명조|바탕|궁서|myeongjo|myungjo|batang|gungsuh|simsun|times new roman|songti|cambria|^georgia$|^(?!.*sans).*serif/i.test(String(name))
      ? "JiniSerif" : "JiniSans";
  }
  function font(px, name, weight, italic) {
    const face = family(name);
    const fallback = face === "JiniSerif" ? '"Noto Serif KR", Batang, serif' : '"Noto Sans KR", "Malgun Gothic", sans-serif';
    const number = weight === "bold" ? 700 : weight === "normal" ? 400 : Number(weight) || 600;
    return (italic ? "italic " : "") + Math.max(100, Math.min(900, number)) + " " + px + 'px "' + face + '", ' + fallback;
  }

  // 글상자 폭과 실제 잉크 높이를 모두 확인하고, 원본의 글자 크기를 상한으로 둔다.
  // 한 줄당 한 번 호출한다. 여러 줄을 전달하면 가장 넓은 줄과 행간도 반영한다.
  function fit(ctx, text, width, height, {
    family: name = "JiniSans", weight = 600, scale = 1, maxPx = Infinity,
    italic = false, lineHeight = 1.2
  } = {}) {
    const lines = String(text ?? "").split(/\r\n?|\n/);
    if (!(width > 0 && height > 0 && maxPx > 0 && scale > 0)) return 0;
    const step = Math.max(1, Number(lineHeight) || 1.2);
    const cap = Math.min(maxPx, height * 1.6 / (1 + step * (lines.length - 1)), 8192);
    const inset = Math.min(0.5, 0.01 * height, 0.01 * width);
    const w = width - inset * 2, h = height - inset * 2;
    ctx.save();
    try {
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      function ratio(px) {
        ctx.font = font(px, name, weight, italic);
        let widest = 0, top = Infinity, bottom = -Infinity;
        for (let i = 0; i < lines.length; i++) {
          const size = ctx.measureText(lines[i]);
          const base = i * px * step;
          widest = Math.max(widest, size.width, (size.actualBoundingBoxLeft || 0) + (size.actualBoundingBoxRight || 0));
          top = Math.min(top, base - (size.actualBoundingBoxAscent ?? px * 0.8));
          bottom = Math.max(bottom, base + (size.actualBoundingBoxDescent ?? px * 0.2));
        }
        return Math.max(widest / w, (bottom - top) / h);
      }
      // 이분 탐색으로 캔버스 픽셀 반올림 때문에 선이 잘리는 현상을 줄인다.
      let lo = 0, hi = cap;
      if (ratio(hi) <= 1) lo = hi;
      for (let i = 0; i < 18 && hi - lo > 0.025; i++) {
        const mid = (lo + hi) * 0.5;
        if (ratio(mid) <= 1) lo = mid;
        else hi = mid;
      }
      return Math.floor(lo * Math.min(1, scale) * 100) / 100;
    } finally {
      ctx.restore();
    }
  }
  window.JiniFonts = Object.freeze({ready, fit, family, font});
})();
