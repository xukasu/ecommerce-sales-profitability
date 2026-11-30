# Customer segmentation findings

The reference model selected **2 segments**. Its sampled silhouette was **0.383**. Refitting with the alternate seed produced an adjusted Rand index of **0.992** on the reference customers.

| Purchase window | Scored customers | Excluded for incomplete merchandise | Repeat share of scored customers |
| --- | ---: | ---: | ---: |
| Reference, 2017-04-01 to 2018-04-01 exclusive | 57,321 | 0 | 2.83% |
| Latest, 2017-09-01 to 2018-09-01 exclusive | 72,247 | 0 | 2.48% |

## Latest segment profiles

| Segment | Customers | Share | Median recency (days) | Median merchandise (BRL) | Repeat share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 13,866 | 19.19% | 34.00 | 85.00 | 2.78% |
| 2 | 58,381 | 80.81% | 205.00 | 89.90 | 2.41% |

## Movement across windows

Of **41,158** customers scored in both windows, **25,456** kept the same assignment (**61.85%**). The adjusted Rand index was **-0.001**. Expected agreement from the two windows’ segment shares was **61.94%**. These figures describe assignment movement as purchases enter or leave the windows and recency changes. Use the transition table to see which movements were most common.

## Management interpretation

Segment 1 has the most recent median purchase in the latest window, and segment 2 has the highest median recorded merchandise. The chance-adjusted comparison shows little evidence of persistent groups between these windows. These profiles provide starting groups for testing engagement approaches. Refresh assignments before each test and compare outcomes with a control group. The historical extract uses final recorded order statuses and item coverage for both windows.

[Method and reproduction](README.md) · [Profiles](profiles.csv) · [Model selection](model_selection.csv) · [Transitions](transitions.csv) · [Validation summary](validation.json)
