# Live Demo Rehearsal Script (S9)

Rehearsed: 2026-12-10, via Streamlit AppTest on the bundled UCI file plus a
live `streamlit run` smoke check (health endpoint → HTTP 200). Target: a
10-minute presentation. Rule for the whole demo (honesty rule): only show
numbers the screen actually computes in the room — recorded measurements
are introduced as recorded, and the synthetic sample is labelled synthetic.

## Before the audience arrives (checklist)

- [ ] Machine plugged in, notifications off, terminal font large.
- [ ] `pip install -r requirements.txt` done once; app starts clean:
      `streamlit run src/app.py` (sidebar shows uploader, thresholds, Mine).
- [ ] `data/Online Retail.xlsx` present (bundled checkbox appears).
- [ ] Slides open on the title slide; this script visible on a second screen/paper.
- [ ] Fallback ready: browser tab with the app already loaded once (warms caches).

## Minute-by-minute script

| Time | Say | Do (exact clicks) | Expected on screen |
|---|---|---|---|
| 0:00 | “Retail Basket Intelligence — association rules that are time-aware, explainable, and honestly evaluated.” (Title slide) | — | Title slide |
| 0:30 | Problem: totals don’t tell you what sells *together*, whether patterns last, what to suggest for a cart, or whether suggestions beat popularity. | Slide 2 | Problem bullets |
| 1:00 | Six capabilities, DATA-01 → EVAL-01. | Slide 3 | Capability grid |
| 1:30 | Dataset: UCI Online Retail, 541,909 lines; generic mapping for any retailer file. | Slide 4 → switch to app | — |
| 2:00 | “Watch the whole pipeline run live.” | Tick **Use bundled UCI** → **Apply column mapping** (~15 s first XLSX parse; keep talking) | Explore: **541,909 → 524,878** (9,288 cancelled, 2,517 non-positive, 5,226 duplicates), KPIs + 3 charts |
| 3:30 | “Nothing has mined yet — mining is lazy, on purpose.” | Point at sidebar status (“no static rules mined yet”), then click sidebar **Mine** | Success caption; footer: **62 static rules mined** (<1 s) |
| 4:00 | Strongest pattern is the Regency teacup family, lift 18×. | **Rules** tab | Rule table; top row `22698 → {22697, 22699}`, support 0.027, confidence 0.71, lift 18.39. Mention sidebar sliders re-mine on click. |
| 5:00 | “Most patterns don’t last all year — only 5 rules even earn the *stable* label, and just 3 of those appear in all 12 windows.” | **Time Compare** tab → tick **precomputed store** → **Run time comparison** (instant JSON load; say it is the labelled P7 snapshot, not live mining) | 12 windows; **5 stable / 89 emerging / 57 fading / 1,135 seasonal** of 1,286 rules |
| 6:30 | “Now the recommender — with reasons.” | **Recommend** tab → cart: search “PINK REGENCY” (22698) → **Recommend** | 22697 + 22699 with *“Support: 0.027, Confidence: 0.707, Lift: 18.39”*. Then cart `POST` → fallback flag + popular items. |
| 8:00 | Evaluation: chronological split, hide-one-item, reliability vs popularity. **Recorded** full-UCI result (10-minute run — not re-run live): 3.1% vs 1.7% @ 5. | Slide 9 chart; optionally open **Evaluation** tab to show the protocol/controls without running | 3.1% bar vs 1.7% bar; “identical 224,057 cases” |
| 9:00 | Testing: 431 tests; every headline number cross-checked UI-vs-backend. | Slide 11 | Test table |
| 9:30 | Limitations honestly: association ≠ causation, seasonal = residual label, outliers, snapshot staleness. Future scope. | Slide 12 | Limitations |
| 10:00 | Close: “discover together-se patterns, track them over time, explain every suggestion, and prove it beats popularity.” Invite questions / live poking. | Back to app | Dashboard |

## Fallback moves (rehearsed, in priority order)

1. **Slow/failed bundled load** (XLSX parse is the only slow step, ~15 s):
   keep narrating over it; if it fails, tick the precomputed store in Time
   Compare first (instant), then retry the checkbox.
2. **Instant full-pipeline path:** upload `docs/demo_sample.csv`
   (**synthetic 10-row fixture — say so**), Apply (headers auto-map:
   SKU/Qty/Date/Price), set Rules “Min product frequency” = 1, click
   **Mine rules** → rules `A↔B`, `C→A`; Recommend cart `A` → `B`.
   Evaluation on the same file: train fraction 0.5, K = 1, frequency 1 →
   **Run evaluation** evaluates in ~1 s, hit rate @ 1 = 75% vs 75% baseline
   on this toy fixture (say: toy numbers, real full-UCI numbers are the
   recorded 3.1% vs 1.7%).
3. **Streamlit hiccup:** reload the page — state rebuilds from the uploader;
   or fall back to the slides’ screenshots-equivalent tables (all demo
   numbers are on slides 4–11).
4. **Questions you may get (one-line answers):**
   - *Why Apriori if FP-Growth is faster in textbooks?* “On this dataset we
     measured FP-Growth slower (2.2× static) with identical output — so
     Apriori is the default and FP-Growth stays selectable. That’s a
     measurement on this dataset, not a general claim about the algorithms.” (P6)
   - *Is lift 18 real or a fluke?* “Support 0.027 over 19,944 baskets is
     ~540 baskets — not a fluke, though still association, not causation.”
   - *Why is hit rate only 3.1%?* “Guessing one exact item among 3,476;
     the fair comparison is baseline 1.7% on identical cases.”
   - *What breaks with a new retailer’s file?* “Only the mapping step —
     required fields are invoice/product/date/quantity/price; everything
     downstream is header-agnostic. We verified that on the UCI headers
     and on synthetic alias-header files (SKU/Qty/Date), not on a real
     second retailer's file.”

## Rehearsal log (2026-12-10)

Automated AppTest run of the happy path on the bundled UCI file:
initial render 0.4 s → bundled ticked (XLSX read) ≈15 s → mapping applied,
524,878 cleaned rows, fingerprint recorded, **no rules yet** → sidebar
**Mine** → **62 rules** in 0.49 s → slider rerun preserved rules. Live
server smoke: `/healthz` → 200. Facts script (backend): cart `22698` →
`22697, 22699` (fallback = False, lift 18.39); cart `POST` → fallback
`85123A, 85099B, 22423`; Time Compare precomputed → 1,286 labelled rules
(5/89/57/1,135). Evaluation numbers in this script are the recorded S6
full-UCI measurements (609 s) and are presented as recorded.

## Honesty register (S10 pass)

Every number shown in this demo is one of: **(a) computed live on screen**
(cleaning counts, 62 rules, top-rule lift, cart explanations, fallback
order, status footer), **(b) the labelled P7 snapshot** (Time Compare
counts — loaded JSON, not mined from an upload), **(c) a recorded earlier
measurement, attributed as recorded** (evaluation 3.1% vs 1.7% @ 5 in
≈609 s; FP-Growth timings), or **(d) the labelled synthetic fixture**
(`docs/demo_sample.csv` fallback path). Full register: report Appendix D.

**Do not claim in Q&A:** that suggestions/forecasts are causal; that
customer personalisation, forecasting, real-time mining or significance
screening exist (future scope, not built); that FP-Growth is generally
slower (measured only on this dataset); that the 5 stable rules all appear
in every window (3 do, 2 appear in 9 of 12); or that the full-UCI
evaluation was re-run live. If unsure whether something was computed in
the room, say which evidence class it belongs to — or don't quote it.
