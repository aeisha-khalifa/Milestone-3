# Hard test set (18 items: 15 need reading + arithmetic, 3 are unanswerable)

| Model | Style | Correct % (all) | Correct % (arithmetic/reading, 15) | Says 'insufficient' % (3) | Answers with invented names |
|---|---|---|---|---|---|
| openai/gpt-oss-120b | few | 72.2 | 66.7 | 100.0 | 0 |
| openai/gpt-oss-120b | zero | 83.3 | 80.0 | 100.0 | 0 |
| openai/gpt-oss-20b | few | 100.0 | 100.0 | 100.0 | 0 |
| openai/gpt-oss-20b | zero | 100.0 | 100.0 | 100.0 | 0 |
| qwen/qwen3.8-27b | few | 88.9 | 86.7 | 100.0 | 0 |
| qwen/qwen3.8-27b | zero | 94.4 | 93.3 | 100.0 | 0 |

Items most often missed (correct in N of 6 model/style cells):

- H16: 3/6  How much quicker was the fastest pit stop of the 2019 season than the fifth fastest?
- H04: 4/6  How many points separated the top two drivers in 1999?
- H10: 4/6  How many years passed between the first and the last Grand Prix at Spa-Francorchamps?
- H15: 4/6  For how many seasons did Jenson Button drive for McLaren?
- H03: 5/6  How many more career podiums does Alain Prost have than Ayrton Senna?
- H18: 5/6  What fraction of his 2021 starts did Max Verstappen win?
- H01: 6/6  Who scored the second-most points for Red Bull between 2015 and 2020, and how many?
- H02: 6/6  By how many points did Sebastian Vettel finish ahead of Fernando Alonso in 2010?
- H05: 6/6  In which of these seasons did Williams win the most races, and how many wins was that?
- H06: 6/6  Which circuit has Lewis Hamilton won at the sixth most often since 2015?
- H07: 6/6  How many points did Sebastian Vettel score for Red Bull between 2015 and 2020?
- H08: 6/6  How many times did Fernando Alonso finish ahead of Lewis Hamilton?
- H09: 6/6  What percentage of front-row starters at Monza finished on the podium?
- H11: 6/6  How many more places did Carlos Sainz gain than Antonio Giovinazzi at the 2019 Brazilian Grand Prix?
- H12: 6/6  By how many milliseconds was the fastest pit stop at the 2022 Monaco Grand Prix quicker than Lewis Hamilton's?
- H13: 6/6  How many drivers retired because of a collision at the 2018 Azerbaijan Grand Prix, and who were they?
- H14: 6/6  How many more times did collisions end races than brake failures in 2016?
- H17: 6/6  How many races did Fernando Alonso win in 2012?
