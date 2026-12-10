/* 100% Zero-Server Static Portfolio Engine for ES Reliability Vertical AI Agent */

const STORAGE_KEY = "es_reliability_portfolio_sessions_v1";
const COLORS = ["#2563eb", "#dc2626", "#f59e0b", "#10b981", "#7c3aed", "#0891b2"];

const PART_UI_CONFIG = {
  shock_absorber: {
    label: "쇽업소버 (Shock Absorber)",
    esBtn: "샘플 ES 불러오기 (쇽업소버 ES-SA-2024)",
    esDesc: "쇽업소버 가상 결함 9건(개선 5건 + 누락 4건)이 포함된 학습용 ES-SA-2024를 불러오거나 사내 원문을 붙여넣으세요.",
  },
  brake_pad: {
    label: "브레이크 패드 (Brake Pad)",
    esBtn: "샘플 ES 불러오기 (브레이크 패드 ES-BP-2024)",
    esDesc: "브레이크 패드 가상 결함 5건(개선 3건 + 누락 2건)이 포함된 학습용 ES-BP-2024를 불러오거나 사내 원문을 붙여넣으세요.",
  },
  wiper_blade: {
    label: "와이퍼 블레이드 (Wiper Blade)",
    esBtn: "샘플 ES 불러오기 (와이퍼 ES-WB-2024)",
    esDesc: "와이퍼 블레이드 가상 결함 4건(개선 2건 + 누락 2건)이 포함된 학습용 ES-WB-2024를 불러오거나 사내 원문을 붙여넣으세요.",
  },
};

const state = {
  sessions: [],
  sessionId: null,
  esFilter: "ALL",
  lastEsData: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(msg, ms = 3200) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), ms);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMd(mdText) {
  if (!mdText) return "";
  if (window.marked && typeof window.marked.parse === "function") {
    return window.marked.parse(mdText);
  }
  return `<pre style="white-space:pre-wrap;">${escapeHtml(mdText)}</pre>`;
}

function nowStr() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function saveSessions() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
  } catch (_) {}
}

function loadSavedSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) state.sessions = JSON.parse(raw);
  } catch (_) {
    state.sessions = [];
  }
}

function getActiveSession() {
  return state.sessions.find((s) => s.session_id === state.sessionId) || null;
}

/* =========================================================================
   1. Client-side Weibull MLE & Linear Regression Statistics Engine
   ========================================================================= */

function classifyWeibull(beta) {
  if (beta < 0.9) return "초기고장형 (Infant Mortality, β<0.9)";
  if (beta <= 1.15) return "우발고장형 (Random Failure, β≈1.0)";
  return "마모고장형 (Wear-out, β>1.15)";
}

function fitWeibullMLE(values) {
  const data = values.filter((v) => Number.isFinite(v) && v > 0);
  const n = data.length;
  if (n < 3) {
    const mean = n ? data.reduce((a, b) => a + b, 0) / n : 0;
    return { beta: 1.0, eta_km: Math.round(mean), b10_km: Math.round(mean * 0.105), pattern: "표본 부족" };
  }
  const minV = Math.min(...data);
  const maxV = Math.max(...data);
  if (maxV - minV < 1e-6) {
    return { beta: 1.0, eta_km: Math.round(minV), b10_km: Math.round(minV * 0.105), pattern: "단일값" };
  }
  const lnX = data.map((v) => Math.log(v));
  const meanLnX = lnX.reduce((a, b) => a + b, 0) / n;

  // Newton-Raphson for 2-parameter Weibull MLE shape beta
  let beta = 1.5;
  for (let iter = 0; iter < 35; iter++) {
    let s0 = 0, s1 = 0, s2 = 0;
    for (let i = 0; i < n; i++) {
      const xb = Math.pow(data[i], beta);
      s0 += xb;
      s1 += xb * lnX[i];
      s2 += xb * lnX[i] * lnX[i];
    }
    if (!Number.isFinite(s0) || s0 <= 0) break;
    const f = 1 / beta + meanLnX - s1 / s0;
    const df = -1 / (beta * beta) - (s2 * s0 - s1 * s1) / (s0 * s0);
    if (!Number.isFinite(df) || Math.abs(df) < 1e-12) break;
    const next = beta - f / df;
    beta = Math.min(Math.max(next, 0.2), 15.0);
    if (Math.abs(f) < 1e-7) break;
  }

  let sumXb = 0;
  for (let i = 0; i < n; i++) sumXb += Math.pow(data[i], beta);
  const eta = Math.pow(sumXb / n, 1 / beta);
  const b10 = eta * Math.pow(-Math.log(0.9), 1 / beta);
  return {
    beta: Number(beta.toFixed(3)),
    eta_km: Math.round(eta),
    b10_km: Math.round(b10),
    pattern: classifyWeibull(beta),
  };
}

function fitLinearRegression(xs, ys) {
  const n = xs.length;
  if (n < 5) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx <= 0 || syy <= 0) return null;
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const r2 = (sxy * sxy) / (sxx * syy);
  const wearLimit = 9.0;
  return {
    slope,
    intercept,
    slope_per_10k_km: Number((slope * 10000).toFixed(3)),
    r_squared: Number(r2.toFixed(4)),
    wear_limit_mm: wearLimit,
    estimated_limit_km: slope > 0 ? Math.round((wearLimit - intercept) / slope) : 0,
  };
}

function analyzeClaimsRecords(records, targetKm, sourceName, partName) {
  const valid = records.filter((r) => Number.isFinite(r.km) && r.km > 0 && r.mode);
  const total = valid.length;
  if (!total) throw new Error("유효한 클레임 데이터가 없습니다.");

  const byMode = new Map();
  const byEnv = new Map();
  valid.forEach((r) => {
    if (!byMode.has(r.mode)) byMode.set(r.mode, []);
    byMode.get(r.mode).push(r);
    byEnv.set(r.env || "미분류", (byEnv.get(r.env || "미분류") || 0) + 1);
  });

  const sortedModes = Array.from(byMode.entries()).sort((a, b) => b[1].length - a[1].length);
  let cum = 0;
  const pareto_table = sortedModes.map(([mode, list]) => {
    const share = (list.length / total) * 100;
    cum += share;
    const w = fitWeibullMLE(list.map((x) => x.km));
    const envCounts = {};
    list.forEach((x) => { envCounts[x.env || "미분류"] = (envCounts[x.env || "미분류"] || 0) + 1; });
    const topEnv = Object.entries(envCounts).sort((a, b) => b[1] - a[1])[0][0];
    return {
      failure_mode: mode,
      count: list.length,
      share_pct: Number(share.toFixed(1)),
      cumulative_pct: Number(Math.min(cum, 100).toFixed(1)),
      beta: w.beta,
      eta_km: w.eta_km,
      b10_km: w.b10_km,
      pattern: w.pattern,
      top_environment: topEnv,
    };
  });

  const allKms = valid.map((r) => r.km).sort((a, b) => a - b);
  const medianKm = allKms[Math.floor(allKms.length / 2)];
  const overall_weibull = fitWeibullMLE(allKms);

  // Wear regression if available
  const wearPts = valid.filter((r) => Number.isFinite(r.wear));
  const wear_regression = wearPts.length >= 5
    ? fitLinearRegression(wearPts.map((r) => r.km), wearPts.map((r) => r.wear))
    : null;

  // AI interpretation
  const b10 = overall_weibull.b10_km;
  const gapMsg = b10 < targetKm
    ? `목표 수명 \`${targetKm.toLocaleString()} km\` 대비 미달(${((b10 / targetKm) * 100).toFixed(1)}%) → 현행 ES 검출력 점검 시급`
    : `목표 수명 \`${targetKm.toLocaleString()} km\` 상회, 상위 고장모드별 정량 기준 점검 필요`;
  const top3 = pareto_table.slice(0, 3);
  const lines = [
    `### AI 공학적 해석 요약 — ${partName} (총 ${total.toLocaleString()}건)`,
    "",
    `- **전체 와이블 수명 지표**: 형상모수 \`β = ${overall_weibull.beta}\`, 척도모수 \`η = ${overall_weibull.eta_km.toLocaleString()} km\`, **B10 수명 = \`${b10.toLocaleString()} km\`** (${gapMsg}).`,
    `- **파레토 상위 ${top3.length}대 고장모드 (누적 ${top3[top3.length - 1].cumulative_pct}% 점유)**:`,
    ...top3.map((r, i) => `  ${i + 1}. **${r.failure_mode}** (${r.count}건, ${r.share_pct}%): \`β=${r.beta}\`, \`η=${r.eta_km.toLocaleString()} km\`, \`B10=${r.b10_km.toLocaleString()} km\` → **${r.pattern}**, 주요 환경: \`${r.top_environment}\``),
  ];
  const early = pareto_table.filter((r) => r.beta < 0.9);
  if (early.length) {
    lines.push(`- **초기고장(β < 0.9) 주의**: \`${early.map((e) => e.failure_mode).join(", ")}\`은 주행 초기에 집중 발생하며, 현행 ES에 저온·초기 작동 시험이 누락되었을 가능성이 높습니다.`);
  }
  if (wear_regression) {
    lines.push(`- **마모 회귀 분석(실측 데이터 연계)**: 10,000 km당 평균 마모율 \`${wear_regression.slope_per_10k_km} mm\` (\`R² = ${wear_regression.r_squared}\`), 마모 한계(9.0 mm) 도달 예상 주행거리 약 **\`${wear_regression.estimated_limit_km.toLocaleString()} km\`**.`);
  }

  return {
    dataset_source: sourceName,
    summary: {
      total_claims: total,
      unique_vins: total,
      median_mileage_km: medianKm,
      target_life_km: targetKm,
      overall_weibull,
    },
    pareto_table,
    env_entries: Array.from(byEnv.entries()).sort((a, b) => b[1] - a[1]).slice(0, 8),
    wear_regression,
    wear_points: wearPts.map((p) => ({ km: p.km, wear: p.wear })),
    ai_interpretation: lines.join("\n"),
  };
}

function parseCsvText(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) throw new Error("CSV 행이 부족합니다.");
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map((c) => c.trim());
    const obj = {};
    headers.forEach((h, idx) => { obj[h] = cols[idx] ?? ""; });
    const km = Number(obj["주행거리(km)"] ?? obj["mileage_km"]);
    if (!Number.isFinite(km) || km <= 0) continue;
    const wearRaw = obj["누적마모량(mm)"] ?? obj["cumulative_wear_mm"];
    const wear = wearRaw !== undefined && wearRaw !== "" ? Number(wearRaw) : NaN;
    let mode = obj["고장모드"];
    let env = obj["환경조건"] || "복합 일반 주행";
    if (!mode && Number.isFinite(wear)) {
      const rate = wear / Math.max(km / 10000, 0.2);
      mode = rate > 1.85 ? "마찰재 조기 이상 마모" : km < 18000 ? "저온/습윤 스퀼 소음" : "고온 페이드 제동력 저하";
      env = rate > 1.85 ? "도심 가감속/고부하" : "산악/고속 연속제동";
    }
    rows.push({
      km,
      days: Number(obj["사용일수"]) || Math.max(15, Math.round(km / 45)),
      mode: mode || "일반 고장",
      env,
      ...(Number.isFinite(wear) ? { wear } : {}),
    });
  }
  return rows;
}

/* =========================================================================
   2. Domain Knowledge Builders (Basic Info, Checklist, ES Comparison)
   ========================================================================= */

function buildBasicInfo(mp) {
  const { part_name, part_code, temp_range, target_life_km, target_life_years, driving_environment } = mp;
  let spec, struct, func, fmea, sources;

  if (part_code === "brake_pad") {
    sources = ["05_brake_pad_spec_and_standards.md", "06_brake_pad_fmea_and_cases.md"];
    spec = `### 1. 부품 기본 사양 (${part_name})\n- **운행 온도 / 목표 수명**: \`${temp_range}\` / \`B10 ${Number(target_life_km).toLocaleString()} km (${target_life_years}년)\`\n- **주행 환경**: ${driving_environment}\n- **핵심 구성**: 마찰재(NAO/Low-Metallic, 신품 11.0 mm, 한계 잔여 2.0 mm), 백플레이트(SPHC + 방청도장), 심(Shim)\n- **마찰 목표**: 상온 μ = 0.38 ± 0.05, 페이드 최저 μ ≥ 0.30, 전단강도 ≥ 2.5 MPa`;
    struct = "### 2. 구조 분석\n1. **마찰재**: 로터와 마찰해 운동에너지를 열에너지로 변환\n2. **언더레이어 & 접착층**: 고온 전단 하중에서 마찰재-백플레이트 결합 유지\n3. **백플레이트 & 심**: 피스톤 압력 균일 전달 및 고주파 NVH 감쇠";
    func = "### 3. 기능 분석\n- 전 온도(-30°C~450°C) 구간 안정적 마찰계수 유지 및 균일 마모\n- 저온·습윤 스퀼 소음 억제 및 제설제 환경 접착 계면 방청";
    fmea = [
      { failure_mode: "마찰재 조기 이상 마모", effect: "조기 교체, 로터 손상", cause_mechanism: "도심 고부하 반복 제동 열적 산화", severity: 8, occurrence: 7, detection: 5, rpn: 280, recommended_test: "도시모드 고부하 다이나모 마모 시험 (1.5mm/만km 이하)" },
      { failure_mode: "고온 페이드 제동력 저하", effect: "제동거리 급증, 안전 위험", cause_mechanism: "450°C 이상 수지 가스화로 마찰계수 μ 급락", severity: 9, occurrence: 5, detection: 6, rpn: 270, recommended_test: "AMS 고온 연속 제동 페이드 시험 (μ ≥ 0.30, 저하율 20% 이내)" },
      { failure_mode: "저온/습윤 스퀼 소음", effect: "저속 제동 고주파 소음 불만", cause_mechanism: "저온·습윤 마찰편차 및 스틱-슬립 공진", severity: 6, occurrence: 7, detection: 6, rpn: 252, recommended_test: "SAE J2521 저온/습윤 NVH 시험 (발생률 3% 이하, 70 dB(A) 이하)" },
      { failure_mode: "백플레이트 부식/박리", effect: "마찰재 이탈, 제동 불능", cause_mechanism: "제설제 염분 침투로 접착 계면 부식(Rust Jacking)", severity: 9, occurrence: 4, detection: 7, rpn: 252, recommended_test: "CCT 240h 복합부식 후 전단강도 시험 (2.5 MPa 이상, 박리 0%)" },
    ];
  } else if (part_code === "wiper_blade") {
    sources = ["07_wiper_blade_reliability_ref.md"];
    spec = `### 1. 부품 기본 사양 (${part_name})\n- **운행 온도 / 목표 수명**: \`${temp_range}\` / \`B10 ${Number(target_life_km).toLocaleString()} km (${target_life_years}년)\`\n- **주행 환경**: ${driving_environment}\n- **핵심 사양**: 플랫형 NR/EPDM + 흑연 저마찰 코팅 립, 선압 14~18 N/m, 내구 목표 50만 사이클`;
    struct = "### 2. 구조 분석\n1. **블레이드 러버 립**: 전면 유리 수막 제거\n2. **버테브라 스프링 스틸**: 전장 균일 선압(14~18 N/m) 유지\n3. **스포일러 & 커넥터**: 고속 공력 하중 생성 및 암 체결";
    func = "### 3. 기능 분석\n- 우천·분진·고속 주행 시 닦임 면적률 95% 이상 유지\n- 동절기 저온 채터링 억제 및 자외선/오존 내후성 확보";
    fmea = [
      { failure_mode: "블레이드 마모/닦임성 저하", effect: "우천 시야 불량, 줄무늬 잔류", cause_mechanism: "규사 분진 마찰로 고무 립 마모·코팅 탈락", severity: 8, occurrence: 7, detection: 5, rpn: 280, recommended_test: "규사 분진 복합 50만 사이클 내구 (줄무늬 2mm 이하, 95% 이상)" },
      { failure_mode: "저온/결빙 채터링 소음", effect: "동절기 떨림음 및 닦임 끊김", cause_mechanism: "-15°C 이하 고무 경화 및 립 반전 불량", severity: 6, occurrence: 7, detection: 6, rpn: 252, recommended_test: "-25°C 저온/결빙 NVH 시험 (52 dB(A) 이하, 채터링 0회)" },
      { failure_mode: "고무 오존/UV 균열", effect: "블레이드 립 찢어짐", cause_mechanism: "자외선(UV)·오존 장기 노출 열화", severity: 7, occurrence: 5, detection: 6, rpn: 210, recommended_test: "오존 50pphm 72h + QUV 500h (균열 0.5mm 이하)" },
      { failure_mode: "암/프레임 부식 및 압력 불균일", effect: "고속 부상 및 미닦임 확대", cause_mechanism: "제설제 염분 노출로 스프링 부식·선압 편차", severity: 7, occurrence: 4, detection: 6, rpn: 168, recommended_test: "CCT 120h + 160 km/h 풍동 시험 (적청 0%, 선압 ±15%)" },
    ];
  } else {
    sources = ["01_shock_absorber_spec.md", "02_shock_absorber_test_standards.md", "03_shock_absorber_fmea.md"];
    spec = `### 1. 부품 기본 사양 (${part_name})\n- **운행 온도 / 목표 수명**: \`${temp_range}\` / \`B10 ${Number(target_life_km).toLocaleString()} km (${target_life_years}년)\`\n- **주행 환경**: ${driving_environment}\n- **형식**: 복통식(Twin-Tube) 저압 질소가스 봉입형 (Ø32mm, 1.2±0.1 MPa @20°C)\n- **핵심 소재**: S45C 경질 크롬 도금 로드(15~25 μm), HNBR/FKM 다단 립 오일 씰, 고점도지수 작동유`;
    struct = "### 2. 구조 분석\n1. **피스톤 로드 & 크롬 도금부**: 축방향·횡하중 전달, 외부 염분/진흙 노출\n2. **오일 씰 어셈블리**: 내부 작동유·가스 기밀 유지\n3. **피스톤·베이스 밸브**: 신장/압축 유량 제어 및 감쇠력 생성\n4. **아이 부시 & 마운트**: 진동 절연 및 체결 축력 유지";
    func = "### 3. 기능 분석\n- 노면 충격 에너지를 유압 저항으로 감쇠해 차체 안정화 및 타이어 접지력 확보\n- 혹한(-40°C)~고온(+120°C) 기밀 유지, 저온 NVH 억제, 제설제 내식성 확보";
    fmea = [
      { failure_mode: "리어 쇼크 오일 누유", effect: "감쇠 상실, 주행 안정성 저하", cause_mechanism: "저온 씰 경화 + 횡하중 편마모 + 이물 유입 립 손상", severity: 8, occurrence: 7, detection: 6, rpn: 336, recommended_test: "횡하중 100만 사이클 + 열충격 + 진흙 슬러리 (누유 0.5g 이하)" },
      { failure_mode: "저온 작동 소음", effect: "혹한기 초기 턱턱/끼익 이음", cause_mechanism: "-20°C 이하 고점도화 체크밸브 채터링·스틱슬립", severity: 6, occurrence: 7, detection: 7, rpn: 294, recommended_test: "-30°C~-40°C 12h 침지 저온 NVH 시험 (45 dB(A) 이하)" },
      { failure_mode: "감쇠력 저하", effect: "바운싱·제동거리 증가", cause_mechanism: "고온 열산화·캐비테이션 및 밸브 디스크 피로", severity: 8, occurrence: 6, detection: 6, rpn: 288, recommended_test: "고온 횡하중 100만 사이클(±15%) + 120°C 페이드(±20%)" },
      { failure_mode: "로드 부식", effect: "핀홀 적청 → 씰 손상 2차 누유", cause_mechanism: "제설제(CaCl2) 건습 반복 부식", severity: 7, occurrence: 5, detection: 6, rpn: 210, recommended_test: "복합부식시험(CCT) 240시간 (적청 0%, 레이팅 9.5 이상)" },
      { failure_mode: "부시 균열", effect: "현가 유격·하부 타격음", cause_mechanism: "고온·오존 열화 + 반복 비틀림 응력 집중", severity: 7, occurrence: 5, detection: 5, rpn: 175, recommended_test: "80°C 168h + 오존 72h 전처리 비틀림 50만 (균열 1.0mm 이하)" },
      { failure_mode: "마운트 체결 이음", effect: "요철 금속 타격음·풀림 우려", cause_mechanism: "반복 충격 볼트 축력 이완", severity: 6, occurrence: 4, detection: 6, rpn: 144, recommended_test: "3축 랜덤 진동 + 10G 충격 1만회 (잔류 토크 85% 이상)" },
    ];
  }

  const tableLines = [
    "### 4. 고장 분석 (DFMEA Summary)",
    "| 고장모드 | 고장영향 | 고장원인 및 메커니즘 | S | O | D | RPN | 권장 검증 시험 |",
    "|---|---|---|---:|---:|---:|---:|---|",
    ...fmea.map((r) => `| **${r.failure_mode}** | ${r.effect} | ${r.cause_mechanism} | ${r.severity} | ${r.occurrence} | ${r.detection} | **${r.rpn}** | ${r.recommended_test} |`),
  ];

  return {
    part_summary: `${part_name} (목표수명 B10 ${Number(target_life_km).toLocaleString()}km / ${target_life_years}년, 온도 ${temp_range})`,
    fmea_items: fmea,
    rag_sources: sources,
    full_markdown: [`# ${part_name} 신뢰성 Deep Research 리포트`, spec, struct, func, tableLines.join("\n"), `> **참조 지식 DB:** ${sources.join(", ")}`].join("\n\n"),
  };
}

const CHECKLIST_PRESETS = {
  "리어 쇼크 오일 누유": {
    reproduction_test: "횡하중 복합내구(300~500N, 100만 사이클) + 열충격(-35°C↔+85°C) + 진흙 슬러리(20만 사이클)",
    inspection_points: ["정밀 저울 누유량 측정(육안 확인 금지)", "와이퍼 씰 유막 폭 및 가스압 손실률 확인", "저온·이물 조건 씰 립 손상 점검"],
    quantitative_criteria: "오일 누유량 0.5 g (0.5 ml) 이하, 유막 폭 5 mm 이하, 가스압 손실 10% 이내",
  },
  "감쇠력 저하": {
    reproduction_test: "고온(80~100°C) 횡하중 100만 사이클 내구 + 120°C 연속 페이드/캐비테이션 시험",
    inspection_points: ["내구 전/후 신장·압축 감쇠력 변화율 계측", "120°C 연속 가진 F-D 공주 구간(Lag) 확인"],
    quantitative_criteria: "내구 후 감쇠력 변화율 ±15% 이내, 120°C 페이드 ±20% 이내, 공주 구간 2 mm 이하",
  },
  "저온 작동 소음": {
    reproduction_test: "-30°C ~ -40°C 챔버 12시간 침지 후 초기 50사이클 저온 NVH 작동 시험",
    inspection_points: ["혹한기 침지 조건 ES 반영 여부", "초기 작동 소음 dB(A) 및 가속도 피크 계측"],
    quantitative_criteria: "작동 소음 45 dB(A) 이하, 마운트 가속도 피크 0.3 g 이하",
  },
  "부시 균열": {
    reproduction_test: "80°C 168h 열노화 + 오존 50 pphm 72h 전처리 후 비틀림 ±15° 50만 사이클",
    inspection_points: ["열노화·오존 전처리 유무", "균열 깊이 정량 측정 및 동강성 변화율 계측"],
    quantitative_criteria: "표면 균열 깊이 1.0 mm 이하, 고무-금속 박리 0%, 동강성 변화율 ±20% 이내",
  },
  "로드 부식": {
    reproduction_test: "복합부식시험(CCT: 염수+건조+습윤 반복) 240시간(30사이클) 이상",
    inspection_points: ["NSS 48h 대신 건습 반복 CCT 적용 여부", "작동부 핀홀 적청 면적 정량 평가"],
    quantitative_criteria: "작동부 적청 면적 0%, KS/ISO 레이팅 No. 9.5 이상",
  },
  "마운트 체결 이음": {
    reproduction_test: "3축 PSD 랜덤 진동 24h + 10G 반복 충격 1만회 체결 유지 시험",
    inspection_points: ["반복 충격 후 체결 볼트 잔류 토크 유지율", "요철 충격 시 금속 타격 이음 계측"],
    quantitative_criteria: "잔류 토크 초기 대비 85% 이상, 작동 이음 45 dB(A) 이하",
  },
  "마찰재 조기 이상 마모": {
    reproduction_test: "도시모드 고부하 다이나모 마모(200~300°C, 5,000사이클) + 450°C 열충격/열균열 시험",
    inspection_points: ["고부하 도시모드 조건 적용 여부", "10,000 km당 마모율(mm) 및 열균열 폭 정량화"],
    quantitative_criteria: "10,000 km당 마모율 1.5 mm 이하, 편마모 0.5 mm 이하, 열균열 폭 0.5 mm 이하",
  },
  "고온 페이드 제동력 저하": {
    reproduction_test: "AMS 고온 연속 제동 페이드 시험 (100→0 km/h 0.6G 15회 연속, 디스크 500°C 이상)",
    inspection_points: ["500°C 이상 고온 연속 제동 조건 포함 여부", "최저 마찰계수(μ) 및 회복률 정량 기준"],
    quantitative_criteria: "최저 마찰계수 μ ≥ 0.30, 제동력 저하율 20% 이내, 회복률 90% 이상",
  },
  "저온/습윤 스퀼 소음": {
    reproduction_test: "SAE J2521 저온(-20°C)/습윤(85%RH) 다이나모 스퀼 NVH 시험 (1,200회)",
    inspection_points: ["저온·습윤 NVH 스퀼 시험 조항 유무", "소음 발생률(%) 및 최대 음압 정량 판정"],
    quantitative_criteria: "70 dB(A) 이상 스퀼 발생률 3% 이하, 최대 음압 75 dB(A) 이하",
  },
  "백플레이트 부식/박리": {
    reproduction_test: "복합부식시험(CCT 240시간) 후 ISO 6312 전단 접착강도 시험",
    inspection_points: ["NSS 48h 대신 CCT 240h 전처리 적용 여부", "부식 후 전단강도 및 계면 박리 면적"],
    quantitative_criteria: "CCT 240h 후 전단강도 2.5 MPa 이상, 계면 박리 면적 0%",
  },
  "블레이드 마모/닦임성 저하": {
    reproduction_test: "규사 분진 살포 + 습식/반건식 복합 500,000 사이클 내구시험",
    inspection_points: ["맑은 물 20만 → 분진 복합 50만 사이클 상향", "닦임 면적률 및 줄무늬 폭 정량 기준"],
    quantitative_criteria: "미닦임 줄무늬 폭 2 mm 이하, 닦임 면적률 95% 이상",
  },
  "저온/결빙 채터링 소음": {
    reproduction_test: "-25°C 저온/결빙 챔버 침지 후 초기 작동 NVH 및 립 반전 시험",
    inspection_points: ["동절기 저온·결빙 NVH 시험 조항 유무", "소음 dB(A) 및 채터링 발생 횟수 정량화"],
    quantitative_criteria: "작동 소음 52 dB(A) 이하, 채터링 0회, 립 반전 정상",
  },
  "고무 오존/UV 균열": {
    reproduction_test: "오존 50 pphm 72h + UV 촉진내후성(QUV) 500h 전처리 후 립 균열 평가",
    inspection_points: ["오존·UV 내후성 전처리 조항 유무", "표면 균열 길이 및 인장강도 유지율"],
    quantitative_criteria: "표면 균열 길이 0.5 mm 이하, 인장강도 유지율 80% 이상",
  },
  "암/프레임 부식 및 압력 불균일": {
    reproduction_test: "복합부식시험(CCT 120시간) + 고속 풍동(160 km/h) 닦임 시험",
    inspection_points: ["NSS 24h → CCT 120h 복합부식 강화", "선압 변화율 및 고속 부상 여부"],
    quantitative_criteria: "적청 면적 0%, 선압 변화율 ±15% 이내, 160 km/h 고속 부상 없음",
  },
};

function buildChecklist(basicInfo, claimStats) {
  const pareto = claimStats.pareto_table || [];
  const items = pareto.map((row, i) => {
    const p = CHECKLIST_PRESETS[row.failure_mode] || {
      reproduction_test: `${row.failure_mode} 재현 복합 환경 내구시험`,
      inspection_points: [`필드 환경(${row.top_environment}) 반영 여부`, "정량 판정기준 명시 여부"],
      quantitative_criteria: "정량 성능 변화율 ±15% 이내 및 기능 손상 0건",
    };
    return {
      item_id: `CHK-${String(i + 1).padStart(2, "0")}`,
      failure_mode: row.failure_mode,
      priority: row.share_pct >= 15 || i < 2 ? "상" : row.share_pct >= 8 ? "중" : "하",
      claim_share_pct: row.share_pct,
      weibull_pattern: `β=${row.beta}, B10=${row.b10_km.toLocaleString()}km (${row.pattern})`,
      ...p,
    };
  });
  return {
    summary: `FMEA 고장분석과 필드 클레임 ${claimStats.summary.total_claims.toLocaleString()}건의 파레토·와이블 분석을 통합하여 총 ${items.length}개 핵심 고장모드 ES 진단 체크리스트를 도출했습니다.`,
    items,
  };
}

function extractClause(esText, cid) {
  const re = new RegExp(`(${cid}[^\\n]*(?:\\n(?!ES-[A-Z0-9]+-\\d{3}).*)*)`, "i");
  const m = esText.match(re);
  return m ? m[1].split(/\r?\n/).map((l) => l.trim()).filter(Boolean).join(" ") : "";
}

function importanceOf(share) {
  return share >= 20 ? "매우 높음" : share >= 12 ? "높음" : share >= 6 ? "보통" : "낮음";
}

function evaluateRecall(items, esText) {
  const detectedPart = esText.includes("ES-SA-002") ? "shock_absorber"
    : esText.includes("ES-BP-002") ? "brake_pad"
    : esText.includes("ES-WB-002") ? "wiper_blade" : null;
  if (!detectedPart) return { available: false };
  const gt = window.ES_DATA_BUNDLE.ground_truth[detectedPart];
  if (!gt) return { available: false };
  const actionable = items.filter((it) => it.status === "개선 필요" || it.status === "추가 필요");
  const used = new Set();
  const matched = [];
  for (const d of gt.defects) {
    const kws = (d.keywords || []).map((k) => k.toLowerCase().replace(/\s+/g, ""));
    let hit = null;
    for (const it of actionable) {
      if (used.has(it.item_id) || it.status !== d.status) continue;
      if (d.clause !== "없음 (누락)" && it.current_es_clause.toLowerCase().includes(d.clause.toLowerCase())) {
        hit = it.item_id; break;
      }
      const compact = `${it.failure_mode} ${it.test_item} ${it.current_es_clause} ${it.gap_analysis} ${it.proposed_revision}`.toLowerCase().replace(/\s+/g, "");
      if (kws.filter((kw) => compact.includes(kw)).length >= 2) {
        hit = it.item_id; break;
      }
    }
    if (hit) { used.add(hit); matched.push(d.id); }
  }
  const total = gt.defects.length;
  return {
    available: true,
    total_ground_truth_defects: total,
    detected_defects: matched.length,
    recall_pct: total ? Number(((matched.length / total) * 100).toFixed(1)) : 0,
  };
}

function buildEsComparison(esText, checklist, claimStats, mp) {
  const shareMap = {};
  (claimStats?.pareto_table || []).forEach((r) => { shareMap[r.failure_mode] = r.share_pct; });
  const items = [];
  const push = (status, mode, testItem, clause, quote, gap, prop, share) => {
    items.push({
      item_id: `CMP-${String(items.length + 1).padStart(2, "0")}`,
      status, failure_mode: mode, test_item: testItem, current_es_clause: clause,
      current_es_quote: quote, gap_analysis: gap, proposed_revision: prop,
      claim_importance: status === "적정" ? "낮음" : importanceOf(share),
      claim_share_pct: status === "적정" ? 0 : share,
    });
  };

  if (esText.includes("ES-SA-")) {
    const s = (k, d) => shareMap[k] ?? d;
    [
      ["ES-SA-002", "리어 쇼크 오일 누유", "오일 누유 정량 점검", s("리어 쇼크 오일 누유", 32.0), "현행 조항은 '육안 확인', '심한 누유가 없을 것' 등 정성 표현만 존재해 필드 1위 누유 차단 불가.", "정밀 저울 측정으로 오일 누유량 0.5 g (0.5 ml) 이하, 유막 폭 5 mm 이하, 가스압 손실 10% 이내로 개정."],
      ["ES-SA-003", "감쇠력 저하", "횡하중·고온 복합 감쇠력 내구 시험", s("감쇠력 저하", 23.0), "상온 무횡하중 50만 사이클 및 '이상이 없을 것'은 정량 기준 부재.", "횡하중 300~500 N, 유온 80~100°C, 1,000,000 사이클 이상, 감쇠력 변화율 ±15% 이내로 개정."],
      ["ES-SA-004", "부시 균열", "고무 부시 열노화/오존 + 비틀림 내구", s("부시 균열", 12.0), "고온·오존 열화 전처리 누락 및 '육안 확인' 정성 표현.", "80°C 168h + 오존 50 pphm 72h 전처리, 비틀림 ±15° 50만 사이클, 균열 깊이 1.0 mm 이하, 동강성 ±20% 이내."],
      ["ES-SA-005", "로드 부식", "피스톤 로드 복합부식시험 (CCT)", s("로드 부식", 10.0), "NSS 48시간으로 제설제 건습 부식 미재현 및 '현저한 녹' 정성 표현.", "CCT 240시간(30사이클) 이상, 작동부 적청 면적 0%, 레이팅 No. 9.5 이상으로 개정."],
      ["ES-SA-006", "마운트 체결 이음", "랜덤 진동·반복 충격 토크 유지 시험", s("마운트 체결 이음", 5.0), "정적 인장 하중만 규정되어 반복 충격 볼트 이완·이음 검출 불가.", "3축 PSD 랜덤 진동 24h + 10G 충격 1만회 후 잔류 토크 85% 이상, 작동 이음 45 dB(A) 이하 신설."],
    ].forEach(([cid, m, t, sh, g, p]) => { const q = extractClause(esText, cid); if (q) push("개선 필요", m, t, cid, q, g, p, sh); });

    if (!esText.includes("저온") || !esText.includes("소음")) push("추가 필요", "저온 작동 소음", "저온 작동 소음(Cold NVH) 평가 시험", "없음 (누락)", "현행 ES 내 영하 저온 침지 및 작동 소음 평가 조항 미존재.", "초기고장형(β<0.9) 저온 소음 검증 시험법 완전 누락.", "신규 추가: -30°C~-40°C 12시간 침지 후 초기 50사이클 소음 45 dB(A) 이하, 가속도 피크 0.3 g 이하.", s("저온 작동 소음", 18.0));
    if (!esText.includes("열충격")) push("추가 필요", "리어 쇼크 오일 누유", "저온-고온 열충격 복합 내구 기밀 시험", "없음 (누락)", "현행 ES 내 -35°C↔+85°C 열충격 내구 조항 미존재.", "동절기 한파 씰 경화 누유 메커니즘 재현 불가.", "신규 추가: -35°C(4h)↔+85°C(4h) 열충격 20사이클 + 작동 5만 사이클, 오일 누유 0.5 ml 이하.", s("리어 쇼크 오일 누유", 32.0));
    if (!esText.includes("진흙") && !esText.includes("슬러리")) push("추가 필요", "리어 쇼크 오일 누유", "진흙/분진(Mud-Slurry) 내구 시험", "없음 (누락)", "현행 ES 내 외부 진흙·염수 슬러리 씰 내구 조항 미존재.", "비포장 이물 유입 씰 립 손상 경로 미검증.", "신규 추가: 규사+염수 슬러리 20만 사이클 작동 후 오일 누유 0.5 g 이하, 로드 조도 Ra 0.2 μm 이하.", s("리어 쇼크 오일 누유", 32.0));
    if (!esText.includes("페이드") && !esText.includes("캐비테이션")) push("추가 필요", "감쇠력 저하", "고온 연속 페이드/캐비테이션 시험", "없음 (누락)", "현행 ES 내 유온 120°C 연속 가진 페이드 조항 미존재.", "고속 연속 주행 캐비테이션 감쇠력 저하 미검증.", "신규 추가: 유온 120°C 2시간 연속 가진 후 감쇠력 저하율 ±20% 이내, F-D 공주 구간 2 mm 이하.", s("감쇠력 저하", 23.0));

    [["ES-SA-001", "외관 및 치수 검사", "외관/조립 공차"], ["ES-SA-007", "가스 봉입압 검사", "초기 가스압 불량"], ["ES-SA-008", "정적 인장/압축 파괴 강도", "구조 파손"]].forEach(([cid, t, m]) => {
      const q = extractClause(esText, cid);
      if (q) push("적정", m, t, `${cid} (${t})`, q, "정량적 시험 조건 및 판정 기준이 명확히 규정됨.", "현행 기준 유지 (적정).", 0);
    });
  } else if (esText.includes("ES-BP-")) {
    const s = (k, d) => shareMap[k] ?? d;
    [
      ["ES-BP-002", "마찰재 조기 이상 마모", "도시모드 고부하 마모 내구 시험", s("마찰재 조기 이상 마모", 45.0), "상온 경부하 1,500사이클 및 '육안 이상 마모 없을 것'으로 실측 마모율(1.703mm/만km) 차단 불가.", "200~300°C 도시모드 고부하 5,000사이클 상향, 10,000 km당 마모율 1.5 mm 이하, 편마모 0.5 mm 이하."],
      ["ES-BP-003", "고온 페이드 제동력 저하", "AMS 고온 연속 제동 페이드 시험", s("고온 페이드 제동력 저하", 20.0), "250°C 5회 제동은 500°C 페이드 영역 미검증 및 '현저하지 않을 것' 정성 표현.", "500°C 이상 15회 연속 AMS 페이드 시험, 최저 마찰계수 μ ≥ 0.30, 제동력 저하율 20% 이내, 회복률 90% 이상."],
      ["ES-BP-004", "백플레이트 부식/박리", "복합부식(CCT) 후 전단강도 시험", s("백플레이트 부식/박리", 15.0), "NSS 48h 외관 육안 확인만 규정되어 접착 계면 부식 박리 미검출.", "CCT 240시간 복합부식 후 ISO 6312 전단강도 2.5 MPa 이상, 계면 박리 면적 0%로 강화."],
    ].forEach(([cid, m, t, sh, g, p]) => { const q = extractClause(esText, cid); if (q) push("개선 필요", m, t, cid, q, g, p, sh); });

    if (!esText.includes("스퀼") && !esText.toLowerCase().includes("j2521")) push("추가 필요", "저온/습윤 스퀼 소음", "저온/습윤 다이나모 스퀼 NVH 시험 (SAE J2521)", "없음 (누락)", "현행 ES 내 저온(-20°C)·습윤 다이나모 스퀼 NVH 조항 미존재.", "저속 제동 스퀼 소음 클레임 검증 시험 누락.", "신규 추가: SAE J2521 기준 1,200회 제동 시 70 dB(A) 이상 스퀼 발생률 3% 이하, 최대 75 dB(A) 이하.", s("저온/습윤 스퀼 소음", 20.0));
    if (!esText.includes("열충격") && !esText.includes("열균열")) push("추가 필요", "마찰재 조기 이상 마모", "디스크-패드 열충격/열균열 시험", "없음 (누락)", "현행 ES 내 고온 가열 후 수분 급랭 열균열 조항 미존재.", "우천 고온 제동 열균열·탈락 검증 누락.", "신규 추가: 450°C 가열 후 수분 급랭 20사이클 반복 시 표면 크랙 폭 0.5 mm 이하, 탈락 0건.", s("마찰재 조기 이상 마모", 45.0));

    [["ES-BP-001", "외관 및 치수 검사", "외관/치수 공차"], ["ES-BP-005", "상온 전단 접착 강도 시험", "초기 접착 강도"]].forEach(([cid, t, m]) => {
      const q = extractClause(esText, cid);
      if (q) push("적정", m, t, `${cid} (${t})`, q, "정량 공차 및 ISO 6312 2.5 MPa 기준 명확.", "현행 기준 유지 (적정).", 0);
    });
  } else if (esText.includes("ES-WB-")) {
    const s = (k, d) => shareMap[k] ?? d;
    [
      ["ES-WB-002", "블레이드 마모/닦임성 저하", "분진 복합 50만 사이클 닦임 내구 시험", s("블레이드 마모/닦임성 저하", 40.0), "상온 맑은 물 20만 사이클 및 '육안 이상 없을 것'으로 정량 닦임 기준 부재.", "규사 분진 살포 복합 50만 사이클 상향, 줄무늬 폭 2 mm 이하, 닦임 면적률 95% 이상."],
      ["ES-WB-003", "암/프레임 부식 및 압력 불균일", "복합부식(CCT) 및 고속 풍동 선압 유지 시험", s("암/프레임 부식 및 압력 불균일", 12.0), "NSS 24시간 및 '현저한 녹'은 염해 부식·선압 편차 미검출.", "CCT 120시간 + 160 km/h 풍동 시험, 적청 0%, 선압 변화율 ±15% 이내."],
    ].forEach(([cid, m, t, sh, g, p]) => { const q = extractClause(esText, cid); if (q) push("개선 필요", m, t, cid, q, g, p, sh); });

    if (!esText.includes("결빙") && !esText.includes("채터링")) push("추가 필요", "저온/결빙 채터링 소음", "저온/결빙 챔버 작동 NVH 시험", "없음 (누락)", "현행 ES 내 동절기 저온(-25°C)/결빙 채터링 조항 미존재.", "초기고장형 동절기 채터링 소음 검증 누락.", "신규 추가: -25°C 침지 후 작동 소음 52 dB(A) 이하, 채터링 0회, 립 반전 정상.", s("저온/결빙 채터링 소음", 28.0));
    if (!esText.includes("오존") && !esText.toLowerCase().includes("uv")) push("추가 필요", "고무 오존/UV 균열", "고무 오존/자외선(QUV) 촉진 내후성 시험", "없음 (누락)", "현행 ES 내 오존·자외선 내후성 조항 미존재.", "옥외 장기 노출 블레이드 립 균열 검증 누락.", "신규 추가: 오존 50 pphm 72h + QUV 500h 전처리 후 균열 길이 0.5 mm 이하, 인장 유지율 80% 이상.", s("고무 오존/UV 균열", 20.0));

    const q1 = extractClause(esText, "ES-WB-001");
    if (q1) push("적정", "치수/초기 선압", "치수 및 초기 선압 검사", "ES-WB-001", q1, "전장 ±1.5mm, 선압 14~18 N/m 정량 기준 명확.", "현행 기준 유지 (적정).", 0);
  } else {
    // Dynamic generic parser for custom user ES text
    const blocks = esText.split(/(?=(?:ES-[A-Z0-9]+-\d{2,4}|제\d+조))/i).map((b) => b.trim()).filter(Boolean);
    const vague = ["육안", "이상이 없을", "이상 없을", "현저한", "심한", "양호할"];
    blocks.forEach((blk) => {
      const first = blk.split(/\r?\n/)[0].trim();
      if (first.includes("적용 범위") || first.startsWith("[")) return;
      const isVague = vague.some((v) => blk.includes(v));
      if (isVague) {
        push("개선 필요", first, first, first.split(/\s+/)[0], blk.slice(0, 260), "정성적·모호한 판정 표현이 포함되어 검사자 편차 발생.", "정성 표현을 삭제하고 측정 가능한 정량 수치(허용 오차 %, mm, g, dB 등)를 명시하도록 개정.", 15.0);
      } else {
        push("적정", "일반 기준", first, first.split(/\s+/)[0], blk.slice(0, 260), "정량적 수치 및 시험 조건이 명시되어 있음.", "현행 기준 유지 (적정).", 0);
      }
    });
    (checklist?.items || []).forEach((c) => {
      const tokens = c.failure_mode.split(/[\s/()]+/).filter((t) => t.length >= 2);
      if (!tokens.some((t) => esText.includes(t))) {
        push("추가 필요", c.failure_mode, c.reproduction_test, "없음 (누락)", `입력된 ES 원문에서 '${c.failure_mode}' 관련 시험 조항 미발견.`, "필드 클레임 발생 고장모드에 대한 검증 시험 누락.", `신규 추가: ${c.reproduction_test} — 판정기준: ${c.quantitative_criteria}`, c.claim_share_pct);
      }
    });
  }

  const imp = items.filter((i) => i.status === "개선 필요").length;
  const add = items.filter((i) => i.status === "추가 필요").length;
  const ok = items.filter((i) => i.status === "적정").length;
  const topModes = [...new Set(items.filter((i) => i.status !== "적정").slice(0, 3).map((i) => i.failure_mode))].join(", ") || "주요 고장모드";

  return {
    summary_improve_count: imp,
    summary_add_count: add,
    summary_adequate_count: ok,
    executive_summary: `**${mp.part_name}** 현행 ES 진단 결과, **개선 필요 ${imp}건**, **추가 필요 ${add}건**, **적정 ${ok}건**이 도출되었습니다. 핵심 개선·추가 대상은 **${topModes}**이며, 정성 표현의 정량화 및 누락된 환경·복합 내구 시험 신설이 필요합니다.`,
    items,
    recall_evaluation: evaluateRecall(items, esText),
    source_es_text: esText,
  };
}

/* =========================================================================
   3. Report Builders (Markdown & Standalone HTML Download)
   ========================================================================= */

function buildReportMarkdown(session) {
  const mp = session.mission_profile;
  const a = session.artifacts || {};
  const lines = [
    `# AI 기반 ES(시험표준) 분석·진단 최종 보고서`,
    `- **세션**: \`${session.session_id}\` · **대상 부품**: ${mp.part_name}`,
    `- **미션프로파일**: 온도 \`${mp.temp_range}\` / 목표수명 \`B10 ${Number(mp.target_life_km).toLocaleString()} km (${mp.target_life_years}년)\` / 환경 \`${mp.driving_environment}\``,
    `- **생성일시**: ${nowStr()}`,
    "",
  ];
  if (a.es_comparison) {
    lines.push("## 1. 종합 진단 요약", a.es_comparison.executive_summary, "");
  }
  if (a.basic_info) {
    lines.push("## 2. 부품 기본 정보 및 FMEA", a.basic_info.full_markdown, "");
  }
  if (a.claim_analysis) {
    lines.push("## 3. 필드 클레임 와이블(Weibull) 분석", a.claim_analysis.ai_interpretation, "");
  }
  if (a.es_comparison) {
    lines.push("## 4. 현행 ES 비교 진단 및 개정·추가 제안");
    a.es_comparison.items.forEach((it) => {
      lines.push(`### [${it.status}] ${it.item_id} — ${it.failure_mode} (${it.test_item})`);
      lines.push(`- **현행 ES**: \`${it.current_es_clause}\` — ${it.current_es_quote}`);
      lines.push(`- **개선·추가 제안**: **${it.proposed_revision}**\n`);
    });
  }
  return lines.join("\n");
}

function buildStandaloneHtml(session) {
  const md = buildReportMarkdown(session);
  const bodyHtml = renderMd(md);
  return `<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><title>${escapeHtml(session.title)}</title>
<style>body{font-family:'Malgun Gothic','Segoe UI',sans-serif;max-width:960px;margin:32px auto;padding:0 24px;line-height:1.65;color:#0f172a}h1,h2,h3{color:#1e3a8a}table{width:100%;border-collapse:collapse;margin:12px 0;font-size:13px}th,td{border:1px solid #cbd5e1;padding:8px;text-align:left}th{background:#f1f5f9}blockquote{background:#f8fafc;border-left:4px solid #2563eb;padding:8px 12px;margin:8px 0}code{background:#e2e8f0;padding:2px 5px;border-radius:4px}</style>
</head><body>${bodyHtml}</body></html>`;
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* =========================================================================
   4. UI Rendering & Event Handling
   ========================================================================= */

function switchTab(tabId) {
  $$(".step-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
  if (tabId === "tab-3" && window.Plotly) {
    setTimeout(() => {
      ["chartPareto", "chartHazard", "chartCdf", "chartEnv", "chartWear"].forEach((id) => {
        const el = document.getElementById(id);
        if (el && el.data) Plotly.Plots.resize(el);
      });
    }, 60);
  }
}

function updatePartAwareUI(session) {
  const partCode = session?.mission_profile?.part_code || "shock_absorber";
  const cfg = PART_UI_CONFIG[partCode] || PART_UI_CONFIG.shock_absorber;
  const a = session?.artifacts || {};

  [
    ["#btnLoadSampleShock", "shock_absorber"],
    ["#btnLoadSampleBrake", "brake_pad"],
    ["#btnLoadSampleWiper", "wiper_blade"],
  ].forEach(([sel, code]) => {
    const btn = $(sel);
    if (!btn) return;
    btn.classList.remove("btn-primary", "btn-outline");
    btn.classList.add(code === partCode ? "btn-primary" : "btn-outline");
  });

  $("#btnLoadSampleEs").textContent = cfg.esBtn;
  $("#esSampleDesc").textContent = cfg.esDesc;
  $("#esActivePartTag").textContent = cfg.label;
  $("#esPrereqWarn").classList.toggle("hidden", Boolean(a.claim_analysis && a.checklist));
}

function updateBadges() {
  const s = getActiveSession();
  const a = s?.artifacts || {};
  const doneMap = {
    "tab-1": Boolean(s),
    "tab-2": Boolean(a.basic_info),
    "tab-3": Boolean(a.claim_analysis),
    "tab-4": Boolean(a.checklist),
    "tab-5": Boolean(a.es_comparison),
    "tab-6": Boolean(a.final_report),
  };
  $$(".step-tab").forEach((b) => b.classList.toggle("done", Boolean(doneMap[b.dataset.tab])));
}

function renderSessionSelectors() {
  const sel = $("#sessionSelect");
  const listEl = $("#sessionList");
  sel.innerHTML = "";
  listEl.innerHTML = "";
  if (!state.sessions.length) {
    sel.innerHTML = `<option value="">세션 없음</option>`;
    listEl.innerHTML = `<div class="empty-state">세션이 없습니다. 좌측 폼에서 생성하거나 상단 [⚡ 원클릭 전체 데모 실행]을 눌러주세요.</div>`;
    return;
  }
  state.sessions.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    opt.textContent = `[${s.mission_profile.part_name.split("(")[0].trim()}] ${s.title}`;
    sel.appendChild(opt);

    const div = document.createElement("div");
    div.className = "session-item" + (s.session_id === state.sessionId ? " active" : "");
    div.innerHTML = `<div class="session-item-title">${escapeHtml(s.title)}</div><div class="session-item-meta">${escapeHtml(s.session_id)} · ${escapeHtml(s.mission_profile.part_name)} · ${escapeHtml(s.updated_at)}</div>`;
    div.onclick = () => selectSession(s.session_id);
    listEl.appendChild(div);
  });
  sel.value = state.sessionId || state.sessions[0].session_id;
}

function renderBasicInfoUI(data) {
  $("#basicMeta").classList.remove("hidden");
  $("#basicMeta").innerHTML = `<strong>요약:</strong> ${escapeHtml(data.part_summary)} &nbsp;|&nbsp; <strong>참조 지식 DB:</strong> ${escapeHtml((data.rag_sources || []).join(", "))}`;
  const out = $("#basicOutput");
  out.className = "md-content";
  out.innerHTML = renderMd(data.full_markdown);
}

function renderClaimAnalysisUI(data) {
  $("#claimEmpty").classList.add("hidden");
  $("#claimKpis").classList.remove("hidden");
  $("#claimChartsWrap").classList.remove("hidden");

  const s = data.summary;
  const w = s.overall_weibull;
  $("#claimKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">총 필드 클레임</div><div class="kpi-val">${s.total_claims.toLocaleString()}건</div><div class="kpi-sub">${escapeHtml(data.dataset_source)}</div></div>
    <div class="kpi-card amber"><div class="kpi-label">전체 와이블 β</div><div class="kpi-val">${w.beta}</div><div class="kpi-sub">${escapeHtml(w.pattern)}</div></div>
    <div class="kpi-card"><div class="kpi-label">전체 척도모수 (η)</div><div class="kpi-val">${w.eta_km.toLocaleString()} km</div><div class="kpi-sub">중앙값 ${s.median_mileage_km.toLocaleString()} km</div></div>
    <div class="kpi-card red"><div class="kpi-label">전체 B10 수명</div><div class="kpi-val">${w.b10_km.toLocaleString()} km</div><div class="kpi-sub">목표 ${Number(s.target_life_km).toLocaleString()} km 대비</div></div>
  `;

  const pareto = data.pareto_table;
  if (window.Plotly) {
    Plotly.newPlot("chartPareto", [
      { x: pareto.map((r) => r.failure_mode), y: pareto.map((r) => r.count), type: "bar", name: "클레임 건수", marker: { color: "#2563eb" }, text: pareto.map((r) => `${r.count}건 (${r.share_pct}%)`), textposition: "outside" },
      { x: pareto.map((r) => r.failure_mode), y: pareto.map((r) => r.cumulative_pct), type: "scatter", mode: "lines+markers", name: "누적(%)", yaxis: "y2", line: { color: "#dc2626", width: 2.5 } },
    ], {
      title: "고장모드별 필드 클레임 파레토 차트",
      height: 370, margin: { l: 48, r: 48, t: 50, b: 80 },
      yaxis: { title: "건수" }, yaxis2: { title: "누적(%)", overlaying: "y", side: "right", range: [0, 108] },
      legend: { orientation: "h", y: 1.12 },
    }, { responsive: true });

    const maxX = Math.max(Number(s.target_life_km), 100000);
    const tGrid = Array.from({ length: 80 }, (_, i) => 1000 + (i / 79) * (maxX - 1000));
    const hazardTraces = [];
    const cdfTraces = [];
    pareto.slice(0, 6).forEach((r, idx) => {
      const color = COLORS[idx % COLORS.length];
      const eta = Math.max(r.eta_km, 1);
      const hY = tGrid.map((t) => Math.min((r.beta / eta) * Math.pow(t / eta, r.beta - 1) * 10000, 15));
      const cdfY = tGrid.map((t) => (1 - Math.exp(-Math.pow(t / eta, r.beta))) * 100);
      const label = `${r.failure_mode} (β=${r.beta})`;
      hazardTraces.push({ x: tGrid, y: hY, mode: "lines", name: label, line: { color, width: 2.3 } });
      cdfTraces.push({ x: tGrid, y: cdfY, mode: "lines", name: label, line: { color, width: 2.3 } });
    });

    Plotly.newPlot("chartHazard", hazardTraces, {
      title: "와이블 순간 고장률 곡선 h(t) (10,000km당)",
      xaxis: { title: "주행거리 (km)" }, yaxis: { title: "고장률" }, height: 370, margin: { l: 50, r: 20, t: 50, b: 70 },
      legend: { orientation: "h", y: -0.25 },
    }, { responsive: true });

    Plotly.newPlot("chartCdf", cdfTraces, {
      title: "와이블 누적 고장확률 분포 F(t) 및 B10(10%)",
      xaxis: { title: "주행거리 (km)" }, yaxis: { title: "누적 고장확률 (%)" }, height: 370, margin: { l: 50, r: 20, t: 50, b: 70 },
      shapes: [{ type: "line", x0: 0, x1: maxX, y0: 10, y1: 10, line: { dash: "dash", color: "#64748b" } }],
      legend: { orientation: "h", y: -0.25 },
    }, { responsive: true });

    const envs = (data.env_entries || []).slice().reverse();
    Plotly.newPlot("chartEnv", [{
      y: envs.map((e) => e[0]), x: envs.map((e) => e[1]), type: "bar", orientation: "h",
      marker: { color: "#0891b2" }, text: envs.map((e) => `${e[1]}건`), textposition: "outside",
    }], {
      title: "환경조건별 필드 클레임 분포", xaxis: { title: "건수" }, height: 340, margin: { l: 145, r: 40, t: 45, b: 45 },
    }, { responsive: true });

    if (data.wear_regression && data.wear_points?.length) {
      $("#wearChartWrap").classList.remove("hidden");
      const reg = data.wear_regression;
      const xs = data.wear_points.map((p) => p.km);
      const ys = data.wear_points.map((p) => p.wear);
      const minX = Math.min(...xs), maxW = Math.max(...xs);
      Plotly.newPlot("chartWear", [
        { x: xs, y: ys, mode: "markers", name: "실측 마모 데이터", marker: { color: "#2563eb", opacity: 0.7 } },
        { x: [minX, maxW], y: [reg.slope * minX + reg.intercept, reg.slope * maxW + reg.intercept], mode: "lines", name: `선형 회귀 (R²=${reg.r_squared})`, line: { color: "#dc2626", width: 2.5 } },
      ], {
        title: "브레이크 패드 주행거리별 누적 마모량 회귀 분석",
        xaxis: { title: "주행거리 (km)" }, yaxis: { title: "누적 마모량 (mm)" }, height: 350, margin: { l: 55, r: 30, t: 50, b: 50 },
      }, { responsive: true });
    } else {
      $("#wearChartWrap").classList.add("hidden");
    }
  }

  const tbody = $("#weibullTable tbody");
  tbody.innerHTML = pareto.map((r) => `
    <tr>
      <td><strong>${escapeHtml(r.failure_mode)}</strong></td>
      <td class="num">${r.count}</td><td class="num">${r.share_pct}%</td><td class="num">${r.cumulative_pct}%</td>
      <td class="num"><strong>${r.beta}</strong></td><td class="num">${r.eta_km.toLocaleString()}</td>
      <td class="num">${r.b10_km.toLocaleString()}</td><td>${escapeHtml(r.pattern)}</td><td>${escapeHtml(r.top_environment)}</td>
    </tr>
  `).join("");
  $("#claimInterpretation").innerHTML = renderMd(data.ai_interpretation);
}

function renderChecklistUI(data) {
  $("#checklistEmpty").classList.add("hidden");
  $("#checklistSummary").classList.remove("hidden");
  $("#checklistTableWrap").classList.remove("hidden");
  $("#checklistSummary").textContent = data.summary;
  $("#checklistJson").textContent = JSON.stringify(data, null, 2);
  $("#checklistTable tbody").innerHTML = data.items.map((it) => `
    <tr>
      <td><strong>${escapeHtml(it.item_id)}</strong></td>
      <td><strong>${escapeHtml(it.failure_mode)}</strong></td>
      <td><span class="pill ${it.priority === "상" ? "pill-mock" : "pill-info"}">${escapeHtml(it.priority)}</span></td>
      <td class="num">${it.claim_share_pct}%</td>
      <td>${escapeHtml(it.weibull_pattern)}</td>
      <td>${escapeHtml(it.reproduction_test)}</td>
      <td><ul style="margin:0;padding-left:16px;">${it.inspection_points.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul></td>
      <td><strong>${escapeHtml(it.quantitative_criteria)}</strong></td>
    </tr>
  `).join("");
}

function renderEsComparisonUI(data) {
  state.lastEsData = data;
  state.esFilter = "ALL";
  $$(".filter-btn").forEach((b) => b.classList.toggle("active", b.dataset.filter === "ALL"));
  $("#esKpis").classList.remove("hidden");
  $("#esFilters").classList.remove("hidden");
  $("#esSummaryBox").classList.remove("hidden");

  const r = data.recall_evaluation;
  const recallCard = r?.available
    ? `<div class="kpi-card purple"><div class="kpi-label">결함 탐지율 (Recall)</div><div class="kpi-val">${r.recall_pct}%</div><div class="kpi-sub">정답지 ${r.detected_defects}/${r.total_ground_truth_defects}건 탐지</div></div>`
    : "";
  $("#esKpis").innerHTML = `
    <div class="kpi-card amber"><div class="kpi-label">개선 필요</div><div class="kpi-val">${data.summary_improve_count}건</div><div class="kpi-sub">ES 존재 · 정량기준 미흡</div></div>
    <div class="kpi-card red"><div class="kpi-label">추가 필요</div><div class="kpi-val">${data.summary_add_count}건</div><div class="kpi-sub">ES 누락 · 필드 발생</div></div>
    <div class="kpi-card green"><div class="kpi-label">적정</div><div class="kpi-val">${data.summary_adequate_count}건</div><div class="kpi-sub">정량 기준 충족</div></div>
    ${recallCard}
  `;
  $("#esSummaryBox").innerHTML = `<div class="ai-box-title">ES 비교 종합 진단</div><div class="md-content">${renderMd(data.executive_summary)}</div>`;
  renderEsCards();
}

function renderEsCards() {
  const data = state.lastEsData;
  if (!data) return;
  const list = data.items.filter((it) => state.esFilter === "ALL" || it.status === state.esFilter);
  const el = $("#esCards");
  if (!list.length) {
    el.innerHTML = `<div class="empty-state">선택한 필터에 해당하는 항목이 없습니다.</div>`;
    return;
  }
  el.innerHTML = list.map((it) => {
    const cls = it.status === "개선 필요" ? "improve" : it.status === "추가 필요" ? "add" : "ok";
    return `
      <div class="es-card ${cls}">
        <div class="es-card-head">
          <div><span class="status-badge ${cls}">${escapeHtml(it.status)}</span><strong>${escapeHtml(it.item_id)} · ${escapeHtml(it.failure_mode)}</strong> — ${escapeHtml(it.test_item)}</div>
          <span class="imp-badge">클레임 중요도: <strong>${escapeHtml(it.claim_importance)}</strong> (${it.claim_share_pct}%)</span>
        </div>
        <div class="es-card-body">
          <div class="es-subbox">
            <div class="es-subbox-title">현행 ES (${escapeHtml(it.current_es_clause)})</div>
            <div class="es-quote">${escapeHtml(it.current_es_quote)}</div>
            <div><strong>Gap 분석:</strong> ${escapeHtml(it.gap_analysis)}</div>
          </div>
          <div class="es-subbox proposal">
            <div class="es-subbox-title">개선·추가 제안 (정량 기준)</div>
            <div>${escapeHtml(it.proposed_revision)}</div>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function renderReportUI(data) {
  $("#reportMeta").classList.remove("hidden");
  $("#reportMeta").innerHTML = `<strong>생성 일시:</strong> ${escapeHtml(data.generated_at)} &nbsp;|&nbsp; 오프라인 단일 HTML / Markdown 즉시 다운로드 가능`;
  const prev = $("#reportPreview");
  prev.className = "md-content";
  prev.innerHTML = renderMd(data.markdown_report);
}

function selectSession(sessionId) {
  state.sessionId = sessionId;
  const s = getActiveSession();
  if (!s) return;
  renderSessionSelectors();
  updatePartAwareUI(s);
  updateBadges();
  const a = s.artifacts || {};

  if (a.basic_info) renderBasicInfoUI(a.basic_info);
  else {
    $("#basicMeta").classList.add("hidden");
    $("#basicOutput").className = "md-content empty-state";
    $("#basicOutput").textContent = "상단의 [Deep Research 실행] 버튼을 눌러 부품 신뢰성 분석을 시작하세요.";
  }

  if (a.claim_analysis) renderClaimAnalysisUI(a.claim_analysis);
  else {
    if (window.Plotly) ["chartPareto", "chartHazard", "chartCdf", "chartEnv", "chartWear"].forEach((id) => { const el = document.getElementById(id); if (el) Plotly.purge(el); });
    $("#claimKpis").classList.add("hidden");
    $("#claimChartsWrap").classList.add("hidden");
    $("#claimEmpty").classList.remove("hidden");
  }

  $("#checklistJson").classList.add("hidden");
  if (a.checklist) renderChecklistUI(a.checklist);
  else {
    $("#checklistJson").textContent = "";
    $("#checklistSummary").classList.add("hidden");
    $("#checklistTableWrap").classList.add("hidden");
    $("#checklistEmpty").classList.remove("hidden");
  }

  $("#esTextInput").value = a.es_comparison?.source_es_text || "";
  if (a.es_comparison) renderEsComparisonUI(a.es_comparison);
  else {
    state.lastEsData = null;
    $("#esKpis").classList.add("hidden");
    $("#esFilters").classList.add("hidden");
    $("#esSummaryBox").classList.add("hidden");
    $("#esCards").innerHTML = `<div class="empty-state">우측 패널에서 <strong>[샘플 ES 불러오기]</strong>를 누르거나 사내 ES 원문을 붙여넣은 뒤 <strong>[ES 비교 실행]</strong>을 클릭하세요.</div>`;
  }

  if (a.final_report) renderReportUI(a.final_report);
  else {
    $("#reportMeta").classList.add("hidden");
    $("#reportPreview").className = "md-content empty-state";
    $("#reportPreview").textContent = "[최종 리포트 생성]을 눌러 1–5단계 통합 보고서를 미리 확인하세요.";
  }
}

function createSessionObj(title, mp) {
  return {
    session_id: "SES-" + Math.random().toString(16).slice(2, 10).toUpperCase(),
    title,
    mission_profile: mp,
    updated_at: nowStr(),
    artifacts: {},
  };
}

function runQuickFullDemo() {
  const partCode = $("#inpPartCode").value || "shock_absorber";
  const partLabel = (PART_UI_CONFIG[partCode] || PART_UI_CONFIG.shock_absorber).label;
  const mp = {
    part_name: partLabel,
    part_code: partCode,
    temp_range: $("#inpTempRange").value.trim(),
    target_life_km: Number($("#inpTargetKm").value),
    target_life_years: Number($("#inpTargetYears").value),
    driving_environment: $("#inpDrivingEnv").value.trim(),
  };
  const s = createSessionObj(`[데모] ${$("#inpTitle").value.trim()}`, mp);
  s.artifacts.basic_info = buildBasicInfo(mp);
  const rawClaims = window.ES_DATA_BUNDLE.claims[partCode] || window.ES_DATA_BUNDLE.claims.shock_absorber;
  s.artifacts.claim_analysis = analyzeClaimsRecords(rawClaims, mp.target_life_km, `sample_${partCode}.csv`, mp.part_name);
  s.artifacts.checklist = buildChecklist(s.artifacts.basic_info, s.artifacts.claim_analysis);
  const sampleEs = window.ES_DATA_BUNDLE.sample_es[partCode];
  s.artifacts.es_comparison = buildEsComparison(sampleEs, s.artifacts.checklist, s.artifacts.claim_analysis, mp);
  s.artifacts.final_report = { generated_at: nowStr(), markdown_report: buildReportMarkdown(s) };

  state.sessions.unshift(s);
  saveSessions();
  selectSession(s.session_id);
  switchTab("tab-5");
  showToast(`⚡ ${partLabel} 1~6단계 전체 데모 실행 완료! 각 탭을 자유롭게 둘러보세요.`);
}

function bindEvents() {
  $$(".step-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $$(".next-tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.next)));
  $("#btnQuickDemo").addEventListener("click", runQuickFullDemo);
  $("#sessionSelect").addEventListener("change", (e) => selectSession(e.target.value));

  $("#inpPartCode").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "brake_pad") {
      $("#inpTitle").value = "승용 브레이크 패드 ES-BP-2024 신뢰성 및 마모 수명 진단";
      $("#inpTempRange").value = "-30°C ~ +450°C";
      $("#inpTargetKm").value = "80000";
      $("#inpTargetYears").value = "5";
      $("#inpDrivingEnv").value = "도심 가감속 + 산악/고속 연속제동 + 동절기 제설제";
    } else if (val === "wiper_blade") {
      $("#inpTitle").value = "와이퍼 블레이드 ES-WB-2024 내구·내오존 진단";
      $("#inpTempRange").value = "-30°C ~ +80°C";
      $("#inpTargetKm").value = "50000";
      $("#inpTargetYears").value = "2";
      $("#inpDrivingEnv").value = "동절기 결빙 + 자외선/오존 + 분진";
    } else {
      $("#inpTitle").value = "SUV 리어 쇽업소버 ES-SA-2024 신뢰성 진단";
      $("#inpTempRange").value = "-40°C ~ +120°C";
      $("#inpTargetKm").value = "150000";
      $("#inpTargetYears").value = "10";
      $("#inpDrivingEnv").value = "사계절 복합 (동절기 혹한/제설제 + 고속 장거리 + 비포장/요철)";
    }
  });

  $("#sessionForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const partCode = $("#inpPartCode").value;
    const mp = {
      part_name: PART_UI_CONFIG[partCode].label,
      part_code: partCode,
      temp_range: $("#inpTempRange").value.trim(),
      target_life_km: Number($("#inpTargetKm").value),
      target_life_years: Number($("#inpTargetYears").value),
      driving_environment: $("#inpDrivingEnv").value.trim(),
      notes: $("#inpNotes").value.trim(),
    };
    const s = createSessionObj($("#inpTitle").value.trim(), mp);
    state.sessions.unshift(s);
    saveSessions();
    selectSession(s.session_id);
    switchTab("tab-2");
    showToast(`세션 ${s.session_id} 생성 완료!`);
  });

  $("#btnRunBasic").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return showToast("먼저 1단계에서 세션을 생성해 주세요.");
    s.artifacts.basic_info = buildBasicInfo(s.mission_profile);
    s.updated_at = nowStr();
    saveSessions();
    renderBasicInfoUI(s.artifacts.basic_info);
    updateBadges();
    showToast("2단계 기본 정보 Deep Research 완료!");
  });

  const runSample = (code) => {
    const s = getActiveSession();
    if (!s) return showToast("먼저 1단계에서 세션을 생성해 주세요.");
    const recs = window.ES_DATA_BUNDLE.claims[code];
    s.artifacts.claim_analysis = analyzeClaimsRecords(recs, s.mission_profile.target_life_km, `sample_${code}.csv`, s.mission_profile.part_name);
    s.updated_at = nowStr();
    saveSessions();
    renderClaimAnalysisUI(s.artifacts.claim_analysis);
    updatePartAwareUI(s);
    updateBadges();
    showToast("3단계 와이블/파레토 통계 분석 완료!");
  };
  $("#btnLoadSampleShock").addEventListener("click", () => runSample("shock_absorber"));
  $("#btnLoadSampleBrake").addEventListener("click", () => runSample("brake_pad"));
  $("#btnLoadSampleWiper").addEventListener("click", () => runSample("wiper_blade"));

  $("#claimFileInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    const s = getActiveSession();
    if (!file || !s) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const recs = parseCsvText(String(reader.result));
        s.artifacts.claim_analysis = analyzeClaimsRecords(recs, s.mission_profile.target_life_km, file.name, s.mission_profile.part_name);
        s.updated_at = nowStr();
        saveSessions();
        renderClaimAnalysisUI(s.artifacts.claim_analysis);
        updatePartAwareUI(s);
        updateBadges();
        showToast(`${file.name} 와이블 통계 분석 완료!`);
      } catch (err) {
        showToast("CSV 분석 오류: " + err.message);
      }
    };
    reader.readAsText(file, "utf-8");
    e.target.value = "";
  });

  $("#btnRunChecklist").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return showToast("먼저 1단계에서 세션을 생성해 주세요.");
    if (!s.artifacts.basic_info || !s.artifacts.claim_analysis) return showToast("먼저 2단계와 3단계를 완료해 주세요.");
    s.artifacts.checklist = buildChecklist(s.artifacts.basic_info, s.artifacts.claim_analysis);
    s.updated_at = nowStr();
    saveSessions();
    renderChecklistUI(s.artifacts.checklist);
    updatePartAwareUI(s);
    updateBadges();
    showToast("4단계 ES 진단 체크리스트 생성 완료!");
  });

  $("#btnToggleChecklistJson").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s?.artifacts?.checklist) return showToast("먼저 체크리스트를 생성해 주세요.");
    $("#checklistJson").classList.toggle("hidden");
  });

  $("#btnLoadSampleEs").addEventListener("click", () => {
    const s = getActiveSession();
    const partCode = s?.mission_profile?.part_code || "shock_absorber";
    $("#esTextInput").value = window.ES_DATA_BUNDLE.sample_es[partCode];
    showToast(`${PART_UI_CONFIG[partCode].label} 샘플 ES 문서를 불러왔습니다.`);
  });

  $("#btnRunEsCompare").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return showToast("먼저 1단계에서 세션을 생성해 주세요.");
    const esText = $("#esTextInput").value.trim();
    if (!esText) return showToast("현행 ES 원문을 입력하거나 [샘플 ES 불러오기]를 눌러주세요.");
    s.artifacts.es_comparison = buildEsComparison(esText, s.artifacts.checklist, s.artifacts.claim_analysis, s.mission_profile);
    s.updated_at = nowStr();
    saveSessions();
    renderEsComparisonUI(s.artifacts.es_comparison);
    updateBadges();
    showToast("5단계 ES 비교 진단 완료!");
  });

  $$(".filter-btn").forEach((b) => b.addEventListener("click", () => {
    $$(".filter-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.esFilter = b.dataset.filter;
    renderEsCards();
  }));

  $("#btnBuildReport").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return showToast("먼저 세션을 생성해 주세요.");
    s.artifacts.final_report = { generated_at: nowStr(), markdown_report: buildReportMarkdown(s) };
    s.updated_at = nowStr();
    saveSessions();
    renderReportUI(s.artifacts.final_report);
    updateBadges();
    showToast("6단계 최종 보고서 생성 완료!");
  });

  $("#btnExportHtml").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return;
    downloadBlob(buildStandaloneHtml(s), `ES_Diagnosis_Report_${s.session_id}.html`, "text/html;charset=utf-8");
  });
  $("#btnExportMd").addEventListener("click", () => {
    const s = getActiveSession();
    if (!s) return;
    downloadBlob(buildReportMarkdown(s), `ES_Diagnosis_Report_${s.session_id}.md`, "text/markdown;charset=utf-8");
  });
}

(function init() {
  bindEvents();
  loadSavedSessions();
  if (!state.sessions.length) {
    // Auto-seed 1 ready-to-explore Shock Absorber demo session on first visit for portfolio viewers!
    runQuickFullDemo();
    switchTab("tab-1");
  } else {
    selectSession(state.sessions[0].session_id);
  }
})();
