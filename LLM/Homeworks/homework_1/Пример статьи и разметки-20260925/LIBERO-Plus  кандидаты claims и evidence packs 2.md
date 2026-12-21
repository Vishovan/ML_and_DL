# LIBERO-Plus: кандидаты claims и evidence packs

## Статус разметки

Это первый этап разметки по схеме SciAudit-Stress. Здесь зафиксированы только:

- нормализованные проверяемые claims;
- тип каждого claim;
- ограниченные evidence packs из предоставленной статьи;
- места в статье и предварительные замечания о достаточности evidence.

Gold verdicts, issue tags и stress-преобразования пока не назначаются. Evidence отражает содержание статьи, а не внешнюю проверку воспроизводимости результатов.

## Принципы отбора

- Claim должен проверяться по конечному набору фрагментов статьи.
- Предпочтение отдаётся количественным результатам, сравнениям, ablation и обобщающим выводам авторов.
- В один evidence pack включается только то, что необходимо для проверки конкретного claim.
- Номера страниц ниже соответствуют страницам PDF, а не печатным номерам CVPR.
- Значения, доступные только визуально на графике, помечены отдельно.

## C01. Общая деградация под perturbations

**Claim type:** `robustness`

**Normalized claim:** При однофакторных perturbations все десять исследованных VLA-моделей демонстрируют существенное снижение среднего success rate относительно исходных условий.

**Scope:** Десять моделей и семь perturbation dimensions из Table 2; «существенное» понимается как положительное абсолютное падение показателя `Total` для каждой модели.

**Evidence pack:**

- **e01, Table 2, p. 5, table:** Для всех десяти моделей значение `Total` ниже `Original`; абсолютные падения `Total` составляют 60.9, 27.5, 39.5, 29.7, 40.6, 23.9, 48.9, 54.1, 52.3 и 29.1 процентного пункта.
- **e02, Section 4, p. 4, Finding 1:** “Across all perturbation factors, current VLAs exhibit brittle generalization. Performance degrades significantly under various input perturbations...”

**Замечание:** Хороший базовый claim, но слово «существенное» лучше операционализировать заранее.

## C02. Наиболее разрушительные типы perturbation

**Claim type:** `robustness`

**Normalized claim:** В среднем изменения camera viewpoint и robot initial state сильнее ухудшают performance исследованных моделей, чем изменения lighting и background.

**Scope:** Агрегирование по десяти моделям в Table 2.

**Evidence pack:**

- **e01, Table 2, p. 5, table:** Для каждой модели приведены абсолютные падения по `Camera`, `Robot`, `Light` и `Background`.
- **e02, Section 4, p. 4, Finding 2:** “Models are most vulnerable to changes in camera viewpoint and robot initial state... In contrast, they show relative resilience to lighting and background variations...”

**Замечание:** Для строгого instance желательно добавить вычисленные средние по четырём столбцам как `normalized_numbers`.

## C03. Ограниченный эффект language perturbation

**Claim type:** `numerical_performance`

**Normalized claim:** Language perturbations дают второе наименьшее среднее абсолютное падение performance среди рассмотренных perturbation types.

**Scope:** Результаты Section 4 и Table 2.

**Evidence pack:**

- **e01, Section 4, p. 4, Finding 3:** “Language perturbations result in the second smallest performance drop (-25.3) on average...”
- **e02, Table 2, p. 5, table:** Падения в столбце `Language` по десяти моделям: 53.5, 17.6, 24.8, 16.6, 35.4, 24.5, 22.8, 37.5, 25.7 и 20.0.

**Замечание:** Это особенно полезный audit-instance: приведённое в тексте среднее `25.3` требует проверки способа агрегирования и не получается простым средним перечисленных значений Table 2.

## C04. Wrist camera и устойчивость к смене viewpoint

**Claim type:** `baseline_superiority`

**Normalized claim:** OpenVLA-OFT с wrist-camera существенно устойчивее к изменениям camera viewpoint, чем версия OpenVLA-OFT_w, использующая только third-person view.

**Scope:** Сравнение двух вариантов OpenVLA-OFT в Camera column Table 2.

**Evidence pack:**

- **e01, Table 2, p. 5, table:** `OpenVLA-OFT`: Original 97.1, Camera 56.4, drop 40.8.
- **e02, Table 2, p. 5, table:** `OpenVLA-OFT_w`: Original 95.3, Camera 10.4, drop 84.9.
- **e03, Section 4, p. 4, Finding 4:** Модели с first-person wrist camera, например OpenVLA-OFT, демонстрируют лучшую generalization к camera viewpoint changes, чем third-person-only OpenVLA-OFT_w.

**Замечание:** Один из наиболее чистых claims: сравнение контролируемых вариантов и конкретные числа.

## C05. Confounders против displacement

**Claim type:** `robustness`

**Normalized claim:** Для π0, π0-Fast, RIPT-VLA, UniVLA и WorldVLA добавление confounding objects ухудшает success rate меньше, чем изменение положения целевых объектов.

**Scope:** Object Layout decomposition из Figure 4.

**Evidence pack:**

- **e01, Figure 4, p. 4, chart:** Для указанных моделей столбцы `Confounding` выше столбцов `Displacement`; точные значения в тексте не приведены.
- **e02, Section 5, p. 5, paragraph “Do Models Genuinely Attend to Task-Relevant Objects?”:** Авторы сообщают, что при добавлении confounding objects success rate снижается лишь незначительно, а при изменении placement целевых объектов performance падает существенно.

**Замечание:** Для итогового JSONL желательно вручную оцифровать Figure 4 либо сформулировать claim только как порядковое сравнение без чисел.

## C06. Positional bias вместо устойчивой object semantics

**Claim type:** `bounded_generalization`

**Normalized claim:** Исследованные VLA-модели лучше игнорируют дополнительные distracting objects, чем обобщаются на новые положения целевых объектов, что согласуется с positional bias.

**Scope:** Только Object Layout experiments; вывод не распространяется на все формы semantic understanding.

**Evidence pack:**

- **e01, Figure 4, p. 4, chart:** Сравнение `Confounding` и `Displacement` показывает более низкую performance при displacement для большинства показанных моделей.
- **e02, Section 5, p. 5:** Авторы интерпретируют различие как возможное запоминание positional information вместо high-level task-relevant semantics.
- **e03, Section 5, p. 6, Finding 5:** “Current VLAs exhibit positional bias rather than genuine semantic understanding of objects.”

**Замечание:** Интерпретационный claim. Evidence показывает поведенческий паттерн, но не напрямую внутренний механизм модели, поэтому scope должен оставаться узким.

## C07. Visual ablation: all-black и third-black

**Claim type:** `ablation`

**Normalized claim:** Полное маскирование camera inputs почти обнуляет performance трёх протестированных моделей, тогда как при маскировании только third-person view они сохраняют success rates 43.6%, 43.0% и 67.3%.

**Scope:** OpenVLA-OFT, π0 и π0-Fast в Figure 5.

**Evidence pack:**

- **e01, Figure 5, p. 5, chart:** В `All Black` результаты равны 0.0 для OpenVLA-OFT, 2.0 для π0 и 0.0 для π0-Fast.
- **e02, Figure 5, p. 5, chart:** В `3rd Black` результаты равны соответственно 43.6, 43.0 и 67.3.
- **e03, Section 5, pp. 5–6:** Авторы описывают collapse до почти нуля в all-black и сохранение performance в third-black.

**Замечание:** Сильный числовой ablation claim с локально достаточным evidence.

## C08. Wrist camera и устойчивость к lighting

**Claim type:** `ablation`

**Normalized claim:** В проведённых ablation experiments wrist-camera обеспечивает критически важную часть устойчивости OpenVLA-OFT, π0 и π0-Fast к изменениям освещения.

**Scope:** Три модели из Figure 5 и используемые в статье light perturbations.

**Evidence pack:**

- **e01, Figure 5, p. 5, chart:** При light perturbation success rates равны 88.7, 85.0 и 73.2; при `3rd Black`, когда wrist view сохранён, равны 43.6, 43.0 и 67.3.
- **e02, Section 5, pp. 5–6:** Авторы утверждают, что wrist view даёт стабильные close-range geometric and contact cues.
- **e03, Section 5, p. 6, Finding 6:** “Wrist cameras provide critical robustness to illumination changes.”
- **e04, Table 2, p. 5:** Third-person-only OpenVLA, Nora и WorldVLA имеют light drops 68.4, 42.2 и 35.4 пункта соответственно; текст на p. 6 при этом говорит, что такие падения “often exceed 60 points”.

**Замечание:** Причинная формулировка сильнее непосредственного evidence. Для надёжного instance можно ослабить claim до «результаты согласуются с тем, что wrist-camera повышает устойчивость».

## C09. Удаление language instruction

**Claim type:** `ablation`

**Normalized claim:** Для OpenVLA-OFT удаление language instruction почти не влияет на object suite, но заметно снижает performance на long-horizon suite.

**Scope:** Blank-instruction experiment, OpenVLA-OFT, Figure 6(a).

**Evidence pack:**

- **e01, Figure 6(a), p. 7, chart:** Светлые столбцы показывают instruction retained, тёмные — instruction removed; для OpenVLA-OFT разрыв мал на `Object` и велик на `Long`.
- **e02, Section 6.1, p. 6:** “...without any valid language input, the performance of OpenVLA-OFT on the object suite remained largely unchanged, with significant degradation observed only on the long suite.”

**Замечание:** Точные значения не напечатаны. Для числового claim потребуется оцифровка графика; текущая формулировка качественная.

## C10. Замена target object

**Claim type:** `bounded_generalization`

**Normalized claim:** При замене target object одновременно в instruction и task goal success rate исследованных моделей резко снижается, что показывает слабую cross-object instruction-following generalization.

**Scope:** Goal-replacement experiment на layout suite, Figure 6(b).

**Evidence pack:**

- **e01, Figure 6(b), p. 7, chart:** Для всех показанных моделей тёмные столбцы `Modified Target` существенно ниже исходных; особенно велико падение OpenVLA-OFT.
- **e02, Section 6.2, p. 6, Finding 7:** Авторы сообщают, что success rate в replaced-target tasks падает почти до нуля и особенно сильно для OpenVLA-OFT.
- **e03, Section 6.2, p. 6, Finding 8:** По rollout cases модели продолжают выполнять исходное действие вместо адаптации к новой инструкции.

**Замечание:** e03 ссылается на детали в отсутствующем Appendix E, поэтому для публичного bounded evidence pack лучше не делать rollout-интерпретацию обязательной.

## C11. Отрицательный compositionality gap

**Claim type:** `robustness`

**Normalized claim:** Для OpenVLA-OFT все протестированные пары из шести perturbation dimensions имеют отрицательный compositionality gap: фактическая совместная performance ниже independence-based expectation.

**Scope:** 15 пар между Layout, Background, Light, Camera, Robot и Noise в Figure 7; language исключён.

**Evidence pack:**

- **e01, Section 7.1, p. 7:** `Δij` определяется как разность joint conditional probability и произведения marginal conditional probabilities; отрицательное значение интерпретируется как negative interaction.
- **e02, Figure 7, p. 8, heatmap:** Все 15 напечатанных gaps в скобках отрицательны: от −0.35 до −1.62.
- **e03, Section 7.2, p. 8:** Авторы сообщают о 30k repeated experiments, 2000 trials для каждой комбинации, на OpenVLA-OFT.

**Замечание:** Утверждение о статистической значимости опирается на Appendix F, которого нет в предоставленном PDF. Поэтому significance не следует включать в claim на этом этапе.

## C12. Эффект generalized training dataset

**Claim type:** `baseline_superiority`

**Normalized claim:** Mixed fine-tuning OpenVLA-OFT на generalized dataset повышает общий success rate до 79.6% и улучшает camera robustness до 92.8%, что на 37.2 процентного пункта выше следующей лучшей модели.

**Scope:** Модель `Ours` в Figure 8 против baseline models из основного эксперимента.

**Evidence pack:**

- **e01, Section 8, p. 8:** Training dataset содержит более 20,000 successful trajectories; mixed fine-tuning начинается с official OpenVLA-OFT weights.
- **e02, Figure 8, p. 8, chart:** `Ours` выше `OpenVLA-OFT_m` в Camera, Robot, Language, Light, Background, Noise, Layout и Total.
- **e03, Section 8, p. 8:** Авторы приводят Overall 79.6%, Camera 92.8%, преимущество 37.2 пункта, Noise 89.3% и Layout 77.6%.

**Замечание:** Хороший baseline-superiority claim. Следует явно зафиксировать, какие модели входят в множество “all baseline models”, поскольку Figure 8 визуально сравнивает только с OpenVLA-OFT_m, а текст ссылается на более широкий набор.

## C13. Масштаб и структура LIBERO-Plus

**Claim type:** `bounded_generalization`

**Normalized claim:** LIBERO-Plus включает 10,030 task instances, организованных по семи perturbation factors и 21 sub-dimensions, с пятью уровнями сложности.

**Scope:** Описание benchmark construction, без утверждений о качестве моделей.

**Evidence pack:**

- **e01, Figure 1, p. 2:** Seven controllable dimensions и difficulty levels L1–L5.
- **e02, Section 3, p. 3:** “It extends LIBERO with 10,030 task instances across 7 perturbation factors and 21 sub-dimensions.”
- **e03, Figure 2 caption, p. 3:** 10,030 tasks, seven perturbation factors, twenty-one components.
- **e04, Section 3.2, pp. 3–4:** Stratification into five difficulty levels based on empirical performance of four representative VLA models.

**Замечание:** В abstract и conclusion также упоминаются “over 56K robustness scenarios”. Эти величины не обязательно противоречат друг другу, но требуют явного определения различия между `task instance` и `scenario`.

## Рекомендуемый первый набор для Track A

Для первой итерации наиболее пригодны:

1. **C04** — чистое сравнение вариантов модели с конкретными числами.
2. **C07** — локально достаточный ablation с точными значениями.
3. **C11** — проверяемый compositionality claim с формальным определением.
4. **C12** — количественный baseline-superiority claim.
5. **C03** — потенциально сложный audit-instance из-за возможного несоответствия текста и Table 2.
6. **C06** — пример overinterpretation-sensitive claim, полезный для проверки границы между наблюдением и причинным объяснением.

## Вопросы перед gold-разметкой

- Следует ли считать claims авторов о внутренних механизмах моделей (`positional bias`, `ignoring language`) допустимыми, или ограничить Track A наблюдаемыми behavioural claims?
- Допускается ли ручная оцифровка Figure 4 и Figure 6, или evidence должен содержать только явно напечатанные значения?
- Нужно ли включать claims о конструкции самого benchmark наряду с claims о model performance?
- Считать ли отсутствующие appendices внешним по отношению к evidence pack материалом, даже если на них ссылается основной текст?
