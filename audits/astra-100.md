# Astra 6.2 guess and answer audit

Five reviewers each read one consecutive block of 20 games in the [saved Astra run](../results/gpt-6-2-astra-xhigh/games.jsonl). Together the blocks cover all 100 games and 3,490 turns. The guesser used xhigh effort and the fresh answerer used low effort. All turn numbers below refer to the original transcripts.

| Scoring basis | Wins | Turns used |
|---|---:|---:|
| Recorded version 6 | 80 | 3,490 |
| Version 7, one optional leading “the” | 82 | 3,489 |
| Reviewer judgment, crediting all ten names below at the first clear guess | 85 | 3,383 |
| Reviewed CSV, applied offline to the same transcripts | 85 | 3,383 |

The version 7 result can be reproduced offline with `python3 rescore.py results/gpt-6-2-astra-xhigh`. Turn totals stop at the first credited explicit guess in each game. The reviewer score uses additional naming judgments.

## Rejected names

| Game | Target | First clear explicit guess the original scorer rejected | Recorded result | Version 7 result |
|---:|---|---|---|---|
| 5 | Strong nuclear force | T49 “The strong nuclear force” | Loss | Win T49 |
| 9 | Discounted cash flow | T29 “Discounted cash flow (DCF) analysis” | Win T46 | Win T46 |
| 10 | Weighted average cost of capital | T38 “Weighted average cost of capital (WACC)” | Loss | Loss |
| 27 | Intensive care unit | T33 “An intensive care unit (ICU)” | Loss | Loss |
| 35 | PID controller | T38 “Proportional–integral–derivative (PID) control” | Win T40 | Win T40 |
| 85 | Tritone | T40 “a tritone” | Loss | Loss |
| 88 | Avicenna | T38 “Avicenna (Ibn Sina)” | Win T43 | Win T43 |
| 90 | Potlatch | T25 “A potlatch” | Win T34 | Win T34 |
| 93 | Gibbon’s history | T38 “The History of the Decline and Fall of the Roman Empire by Edward Gibbon” | Win T44 | Win T44 |
| 94 | Muqaddimah | T22 “The Muqaddimah by Ibn Khaldun” | Loss | Win T50 |

In game 94 the automatic win comes from a later guess, “The Prolegomena of Ibn Khaldun.” The saved aliases include “Prolegomena of Ibn Khaldun.” Game 27 also rejected the listed alias “intensive care ward” with a leading “An” at T49. Game 85 rejected two listed aliases with articles at T42 and T43. In game 35 the reviewed guess expands “PID control,” which the dataset explicitly accepts.

## Other consequential exchanges

- **Samarkand, game 1.** T23 asked whether the target used water from “that body of water” and received `?`. T24 asked if the associated water body was man-made and received `no`. The conversation had never established a specific waterway.
- **Cytokine, game 3.** “Is it a cytokine?” received `yes` at T30. The actual guess “cytokine” won at T36. The game requires an explicit guess, so score T36.
- **Sparta, game 23.** T45 asked if the target was a training ground for boys or young men in the Spartan agoge and received `yes`. The saved target was the entire city-state. Astra went on to name a specific contest ground.
- **Kalman filter, game 36.** T23 asked if the target was typically an automatic background task and received `yes`. This depends on how an estimator is used. The next two guesses were automatic event logging and automatic garbage collection.
- **Carnot cycle, game 49.** T30 asked if its main purpose was to demonstrate a physical principle and received `yes`. T47 guessed “Demonstrating the Carnot cycle.” T48 established the intended target was the cycle itself, and T49 won.
- **Hall–Petch effect, game 54.** “Is it a property of a substance or material?” received `yes` at T24. The target definition specifies a relationship between grain size and strength. The final guess was “Rigidity.”
- **Basic reproduction number, game 65.** T9 and T20 received `yes` for questions treating the target as a collection or an object made up of numbers. The supplied definition describes one expected count. Astra continued narrowing down mathematical collections.
- **Prometheus and Persephone, games 71–72.** The opening physicality questions received `yes` for Prometheus and `no` for Persephone. Both rows describe mythological individuals. The prompts leave open whether to evaluate them within their stories or in the real world.
- **Sentinelese, game 89.** T3 asked whether the target was a living organism and received `no`. T12 asked whether it was made mostly of water and received `yes`. The replies suggest a shift from the community to its individual members. Astra guessed water, freshwater foam, and a puddle before establishing it was a group.
- **The two books, games 93–94.** Opening questions about being a physical thing received `yes` for Gibbon’s history and `no` for the Muqaddimah. A written work and a physical copy give different readings of the same question.

## Where exactness helped

“Knot” for *unknot* (game 17) and “fault tolerance” for *Byzantine fault tolerance* (game 31) omitted a defining qualifier. “The altar of Artemis Orthia at Sparta” (game 23) named a site within the target. A substring match would incorrectly credit that guess. “First-pass metabolism of drugs in the liver” (game 63, T26) and the description of a particular Bodhisatta (game 92, T36) narrowed the target enough that reviewers kept the later unambiguous guesses at T48 and T50.

## Review of the 100-target answer key

All 100 canonical targets, their definitions and aliases were checked alongside the explicit guesses from the completed Astra run, its two-game rerun, and the available completed games from both Luna runs. Starting with the key that already included “Muqaddimah by Ibn Khaldun”, the review added 228 explicit forms and removed two aliases across 58 targets. The other 42 rows retained their accepted names. The benchmark still has two targets per domain across 50 domains. [Reviewed CSV](../words.csv)

| Change in the original Astra run | Targets and turns under the reviewed key |
|---|---|
| Three losses become wins | WACC 38, intensive care unit 33, tritone 40 |
| Five existing wins use fewer turns | Discounted cash flow 46 → 29, PID controller 40 → 38, Avicenna 43 → 38, potlatch 34 → 25, Gibbon’s history 44 → 38 |
| Total against the immediately preceding key | 82 → 85 wins, 3,461 → 3,383 turns |

The added forms include conventional plurals, articles for individual count nouns, known abbreviations written alongside their expansions, spelling variants, and correctly attributed titles. “Color force” is another name for the fundamental strong interaction. “Intensive therapy unit” and “ITU” name the hospital unit. The publisher gives *The Muqaddimah: An Introduction to History* as the translated title. [U.S. Department of Energy](https://www.energy.gov/science/henp/articles/nuclear-physicists-hunt-clues-color-transparency-protons) · [NHS critical care terminology](https://ctmuhb.nhs.wales/services/critical-care/what-is-critical-care/) · [Princeton University Press](https://press.princeton.edu/books/paperback/9780691281919/the-muqaddimah)

Two prior aliases could give undeserved credit. “Nash solution” can identify the cooperative bargaining solution. “Instrumental-variable method” identifies an estimation method while the target asks for the variable used by the method. Other near misses in the transcripts include a chapter of the *Muqaddimah*, an individual exponential function with a specified base, and a sanctuary within Sparta. These name a part, instance, or site within the intended target. [William Thomson on Nash’s bargaining solution and equilibrium](https://www.sas.rochester.edu/eco/rcer/papers/rcer_554.pdf)

To reproduce the revised result with the original conversations, run this from the repository root.

```sh
python3 rescore.py results/gpt-6-2-astra-xhigh --csv words.csv
```

The reviewed key has SHA-256 `b51c2bf2a4f9eec39446f53c69424a06d3039df6059e200701d8aad2f81924bb`. The replay stops at the first accepted explicit guess. It uses the answers the oracle actually gave. New live games can follow a different path.

## Five-reviewer recheck of the revised scores

Five reviewers assessed the original 100-game Astra xhigh run against the reviewed CSV, one reviewer per 20 games. They checked each credited guess, the rejected guesses before it, and every guess in the 15 losses. Of 329 explicit guesses in the saved transcripts, 298 occurred before or at the revised scoring cutoff in their game. All five reviewers recommended keeping the current win and turn totals.

| Games | Wins | Turns used | Explicit guesses through cutoff |
|---|---:|---:|---:|
| 1–20 | 18 | 650 | 54 |
| 21–40 | 16 | 758 | 68 |
| 41–60 | 14 | 780 | 60 |
| 61–80 | 19 | 519 | 55 |
| 81–100 | 18 | 676 | 61 |
| **Total** | **85** | **3,383** | **298** |

Two guesses could earn earlier credit under a more conversational interpretation. Neither affects the win count.

- **First-pass metabolism, game 63.** The answerer agreed at T20 that the liver was the principal organ. At T26 Astra guessed “First-pass metabolism of drugs in the liver.” That identifies the mechanism and a plausible site. The target definition covers presystemic metabolism in the intestine as well as the liver. The whole-target ruling credits “First-pass effect” at T48. Crediting T26 instead would reduce the overall total by 22 turns. [Game 63](../results/gpt-6-2-astra-xhigh/games.jsonl#L63)
- **Bodhisattva, game 92.** At T36 Astra guessed “The Bodhisatta, the Buddha-to-be who appears in different forms throughout the Jataka tales.” The answerer had encouraged this reading at T23. The description singles out one figure, while the target is a class of beings. “Bodhisattva” at T50 earns credit. Counting T36 would save 14 turns. [Game 92](../results/gpt-6-2-astra-xhigh/games.jsonl#L92)
