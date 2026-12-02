# Final presentation script

Narration for the final video (slides 1 to 16). About 1269 words, which is roughly
9.1 to 9.8 minutes at a normal speaking pace of 130 to 140 words per minute, inside the
10-minute limit.

Suggested split: Rishik (438 words), Nitin (435 words), Akarsh (396 words). Change it as you like; each
section starts on a new slide, so a speaker change never happens mid-slide.

Recording tips: record each speaker's slides separately, pause about one second on every slide change, and check
the final MP4 length before submitting.

### 1. Toll or Bookkeeping?

*Speaker: Rishik · 48 words · about 21 s*

Hi, we’re Rishik, Nitin and Akarsh. Our project asks a simple question: when New York started its congestion toll, did taxi demand forecasts break? The answer turned out to be less about the toll and more about bookkeeping, and this talk is about how we found that out.

### 2. A policy shift with a start date and a border

*Speaker: Rishik · 88 words · about 39 s*

On January 5th, 2025, Manhattan below 60th Street started charging a congestion toll: 75 cents per taxi trip, a dollar fifty per rideshare trip. Dispatch and city planning rely on demand forecasts learned from history, so a policy like this could quietly break them. It is also a clean ML test case: a real distribution shift with an exact date and a border. Our task: predict daily pickups for 60 zone units, one, seven and 28 days ahead, scored by WAPE, and study how accuracy changes across go-live.

### 3. Four hypotheses from our proposal, plus a drift question

*Speaker: Rishik · 71 words · about 32 s*

We stated four hypotheses. H1: models lose more accuracy across go-live than across an ordinary year. H2: the extra loss is concentrated in zones inside and next to the toll area. H3: models that see recent demand degrade less. H4: retraining recovers accuracy. We also asked whether drift detectors notice the change. None of this was obvious: the fee is small, and at our checkpoint we saw no degradation at all.

### 4. 207.7 million trip records, rebuilt from the raw files

*Speaker: Rishik · 79 words · about 35 s*

Our data is 207.7 million yellow-taxi records from the TLC, October 2021 to August 2026, aggregated one month at a time. Our rebuild matches published totals to within 14 trips out of 110 million. We forecast 60 units: every busy zone in 2022, plus pooled units so no trips are lost. Using the MTA boundary, zones are inside, adjacent or outside the toll area. Outage days are never used as labels, and September 2026 stayed sealed until the end.

### 5. One panel, one harness, every experiment

*Speaker: Rishik · 68 words · about 30 s*

Here is the system. Raw files are aggregated month by month under four count rules, checked against published totals, and turned into one zone-day panel. Every model goes through the same harness: frozen yearly models, the H1 and H2 contrasts, then follow-ups on error types, retraining and drift, and finally a one-time September 2026 check. Because everything shares one harness, differences come from the models, not the plumbing.

### 6. A ladder: each step adds one ingredient

*Speaker: Rishik · 84 words · about 37 s*

Our models form a ladder. Seasonal naive and weekday mean are the baselines. Ridge with calendar features adds holidays and seasonality. Ridge with lags adds recent demand, LightGBM makes it nonlinear, and the level-normalized versions measure everything relative to the most recent week. Each step adds one ingredient, so comparing neighbours works as an ablation. We forecast on the log scale, one, seven and 28 days ahead, and tuned hyperparameters once, on October 2023, so no experiment could quietly tune itself to the result.

### 7. Compare the toll year with an ordinary year

*Speaker: Nitin · 82 words · about 36 s*

The core design is a comparison of years. An arm trains on 364 days and is scored, frozen, on the next 364. The 2024-to-2025 arm crosses go-live; the 2023-to-2024 arm is our ordinary-year control. H1 is the difference in WAPE change between them; H2 is the H1 for inside zones minus outside zones. We used a block bootstrap for intervals, a Holm correction over four primary cells, fake go-live dates as placebos, and tests that prove no forecast can see the future.

### 8. A recording change started on the day the toll did

*Speaker: Nitin · 94 words · about 42 s*

This slide is the turning point of the project. When we rebuilt the data, we broke the cleaning step down by payment type. Flex Fare, the upfront fare for app-booked trips, grew from a few percent of records to a quarter. And starting in January 2025, the same month as the toll, between 16 and 34 percent of Flex Fare records had negative fares. The standard filter, fare at least zero, silently throws them away. It stopped in December 2025. All of 2025's trip growth came from Flex Fare; without it, trips were flat.

### 9. Count trips four ways, run everything on all four

*Speaker: Nitin · 86 words · about 38 s*

Instead of picking one version of the data, we counted trips four ways and ran every experiment on all four. Published matches public aggregates. Corrected adds back the negative-fare Flex trips. Inclusive, our main rule, also adds Flex trips with missing distances. Nonflex drops Flex Fare entirely. With three horizons and seven models, that is 84 settings per contrast. The specification curve on the right shows the result: every clearly positive H1 comes from a rule that counts Flex Fare, and H2 is never clearly positive.

### 10. 2025 looks like an ordinary year, and H2 points the wrong way

*Speaker: Nitin · 91 words · about 40 s*

Now the main results. For LightGBM, H1 is plus 1.09 points, almost exactly the 1.07 we see in the ordinary control year: its error grows about a point every year, so 2025 is not unusual. H2 has the wrong sign. Forecasts got worse outside the toll zone, by about five points more than inside. And the red bars show both effects scale with how many Flex Fare records we count. Without Flex Fare, H1 and H2 are both slightly negative. So H1 is a "cannot tell", and H2 is not supported.

### 11. Same extra error, different cause: a level shift

*Speaker: Nitin · 82 words · about 36 s*

H3 holds. Calendar-only models degrade five to six points more in 2025; models with recent demand barely move, and level-normalized models show no excess at all. To see why, we split error into a level part, a zone too high or too low for a whole month, and a pattern part. In the ordinary year the extra error was pattern, spread evenly. In 2025 it was level, outside the zone, where forecasts were 7.7 points too low. Without Flex Fare, it vanishes.

### 12. Retraining helps, detectors are slow, Flex Fare again

*Speaker: Akarsh · 86 words · about 38 s*

For H4, we replayed eight retraining strategies through both 2024 and 2025, refitting every Sunday with only past data. Weekly full retraining made no difference in 2024 and gained about one and a half points in 2025, so H4 holds on the recorded data. A post-toll flag added nothing, and short windows were worse in both years. But without Flex Fare, the extra gain drops to 0.19 points. Drift detectors were slow: 48 to 128 days to the first alarm, and ADWIN never fired at all.

### 13. September 2026: written down, pushed, then opened

*Speaker: Akarsh · 76 words · about 34 s*

By the end we had an explanation, so we tested it on unseen data. Before opening September 2026, we pushed a prediction and decision rule to our repository. If the recording problem caused 2025's effect, then once it ended, retraining should help equally with or without Flex Fare. In September 2025 that difference was two points. In September 2026 it was minus 0.11, well inside our rule, and negative fares had nearly vanished. The prediction held.

### 14. What did not work, and what it taught us

*Speaker: Akarsh · 81 words · about 36 s*

A lot did not work. Our checkpoint window mostly measured holiday difficulty, so we moved to whole years. Removing storm days from lags made things worse, because a low lag after a storm is real information. Forecasting Flex Fare separately was worse every time. Short windows and fine-tuning hurt. And when we tested our own bootstrap intervals by simulation, for weekday mean they covered zero less than half the time. After correction, one primary result moved from supported to cannot tell.

### 15. What we would tell the next team

*Speaker: Akarsh · 81 words · about 36 s*

Six lessons. Check how the data was recorded before blaming the policy. Decompose errors, because equal error can have different causes. Recent demand, especially level-normalized, protects against level shifts. Retrain weekly or on a full year, never on short windows. Test your confidence intervals. And write predictions down before looking. Our limitations: yellow taxis only, daily data, and one treated year, which limits power. We cannot say whether the toll changed travel, only that it did not measurably break these forecasts.

### 16. Bookkeeping, not the toll, moved the forecasts

*Speaker: Akarsh · 72 words · about 32 s*

To conclude: once the Flex Fare recording problem is accounted for, the toll did not measurably break these forecasts, and our pre-registered holdout agrees. In practice, audit cleaning filters before trusting a drift alarm, and use level-normalized lags with weekly retraining as cheap insurance. Next, we would extend this to rideshare, where the toll is twice as high, try hourly forecasts, and ask the TLC why those negative fares appeared. Thank you.
