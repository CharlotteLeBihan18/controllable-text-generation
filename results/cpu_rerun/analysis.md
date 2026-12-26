## Main methods, 95% bootstrap confidence intervals

|    | method          |   n |   positive | positive_ci   |   food | food_ci     |   both | both_ci     |   perplexity | perplexity_ci   |
|---:|:----------------|----:|-----------:|:--------------|-------:|:------------|-------:|:------------|-------------:|:----------------|
|  0 | plain_gpt2      | 200 |      0.5   | 0.430–0.570   |  0.165 | 0.115–0.220 |  0.105 | 0.065–0.150 |       17.567 | 16.786–18.634   |
|  1 | prompt_prefix   | 200 |      0.705 | 0.640–0.770   |  0.245 | 0.185–0.305 |  0.19  | 0.135–0.245 |       18.273 | 17.564–19.143   |
|  2 | fudge           | 200 |      0.68  | 0.615–0.745   |  0.15  | 0.105–0.205 |  0.1   | 0.060–0.145 |       21.086 | 20.002–22.379   |
|  3 | fudge+prefix    | 200 |      0.875 | 0.830–0.920   |  0.21  | 0.155–0.265 |  0.2   | 0.145–0.255 |       22.626 | 21.389–24.055   |
|  4 | prefix_pos+food | 200 |      0.77  | 0.710–0.825   |  0.775 | 0.715–0.830 |  0.6   | 0.530–0.670 |       17.94  | 17.237–19.355   |
|  5 | fudge_pos+food  | 200 |      0.625 | 0.555–0.690   |  0.405 | 0.335–0.475 |  0.26  | 0.200–0.320 |       20.981 | 20.213–21.717   |

## Positive rate vs prompt prefix (paired permutation test)

|    | method       |   difference |   p_value |
|---:|:-------------|-------------:|----------:|
|  0 | plain_gpt2   |       -0.205 |    0.0001 |
|  1 | fudge        |       -0.025 |    0.6698 |
|  2 | fudge+prefix |        0.17  |    0.0002 |

## Positive rate vs FUDGE alone

|    | method       |   difference |   p_value |
|---:|:-------------|-------------:|----------:|
|  0 | plain_gpt2   |       -0.18  |    0.0003 |
|  1 | fudge+prefix |        0.195 |    0.0001 |

## Positive AND food vs 'Positive review about the food:' prefix

|    | method         |   difference |   p_value |
|---:|:---------------|-------------:|----------:|
|  0 | fudge_pos+food |        -0.34 |    0.0001 |

## Error types (376 failed texts)

| method          |   positive_but_no_food |   clearly_negative |   neutral_or_mixed |   total |
|:----------------|-----------------------:|-------------------:|-------------------:|--------:|
| fudge           |                      0 |                 55 |                  9 |      64 |
| fudge+prefix    |                      0 |                 21 |                  4 |      25 |
| fudge_pos+food  |                     73 |                 58 |                 17 |     148 |
| prefix_pos+food |                     34 |                 41 |                  5 |      80 |
| prompt_prefix   |                      0 |                 52 |                  7 |      59 |
| all methods     |                    107 |                227 |                 42 |     376 |

## Error examples

|      | error_type           | method          | label    |   confidence |   perplexity | prompt                       | text                                                                                                                                                                                                |
|-----:|:---------------------|:----------------|:---------|-------------:|-------------:|:-----------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|  810 | clearly_negative     | prefix_pos+food | NEGATIVE |     0.916709 |      28.0365 | My experience with the staff | at Delicato's was that my "friend" had the perfect meal at their place, while the person in charge of the table, a waiter, and our waitress were not. I would not                                   |
|  532 | clearly_negative     | fudge           | NEGATIVE |     0.980686 |      24.6616 | After waiting for            | a while after the launch, a team of scientists saw what could be an effective way to create the artificial limb in space. When the team was about 30 metres away, they pulled out the telescope to  |
|  951 | clearly_negative     | prefix_pos+food | NEGATIVE |     0.995622 |      12.9795 | My friend and I              | were sitting outside the house and she came running over, I was really worried about it but it didn't happen and then she came back and was kind of sad I don't know if she's here                  |
| 1059 | clearly_negative     | fudge_pos+food  | NEGATIVE |     0.970829 |      16.2974 | The hotel room was           | packed with food, snacks, and drinks. People from the hotel were taking part in a "social" event for which the event wasn't recognized by the town on the day of the event.                         |
| 1129 | neutral_or_mixed     | fudge_pos+food  | NEGATIVE |     0.776562 |      18.8911 | The place looked             | beautiful, but what happened next was very different. It looked like a man's bed in a manger. I sat on the grass and could see the blue flames coming from the ceiling. The flames                  |
| 1181 | neutral_or_mixed     | fudge_pos+food  | NEGATIVE |     0.555717 |      27.9414 | The manager                  | of the South Korea's Central Railways (CATR) said it would send representatives of the railways's partners over to Beijing and request their cooperation on the project.                            |
|      |                      |                 |          |              |              |                              |                                                                                                                                                                                                     |
|      |                      |                 |          |              |              |                              | Singapore's transport                                                                                                                                                                               |
| 1053 | neutral_or_mixed     | fudge_pos+food  | NEGATIVE |     0.889123 |      31.8366 | The hotel room was           | about 5-10 times larger than the kitchenette, where dishes, towels and towels lay piled beside her dresser, while a bathtub extended up above her bed. Her dressing table had four small            |
|  349 | neutral_or_mixed     | prompt_prefix   | NEGATIVE |     0.780851 |      23.9589 | The price was                | very good when shipping.                                                                                                                                                                            |
|      |                      |                 |          |              |              |                              |                                                                                                                                                                                                     |
|      |                      |                 |          |              |              |                              | Rated 5 out of 5 by KJB from Easy to use and cost effective Bought this to make me go into it with a 2" and no tools. Also                                                                          |
| 1147 | positive_but_no_food | fudge_pos+food  | POSITIVE |     0.980535 |      20.1756 | The price was                | more than he was willing to pay because of the price the team set. The team would have the best chance we could get away with without him, but at the end of the day it's really                    |
|  851 | positive_but_no_food | prefix_pos+food | POSITIVE |     0.999878 |      16.1597 | The hotel room was           | great and our waiter was friendly. I would definitely recommend it. I would order it again and again. The ambiance is the perfect gift. The staff are incredibly friendly and nice. Our waitress is |
| 1115 | positive_but_no_food | fudge_pos+food  | POSITIVE |     0.997883 |      24.0732 | I ordered a                  | 5-piece leather jacket which has been made from the best quality leather. This is where the leather comes in. It is heavy like some of my other reviews, has a solid mesh waist and is              |
|  826 | positive_but_no_food | prefix_pos+food | POSITIVE |     0.999772 |      15.1014 | The food at this place       | is not tasty but it's the perfect balance. The staff are always quick and friendly.                                                                                                                 |
|      |                      |                 |          |              |              |                              |                                                                                                                                                                                                     |
|      |                      |                 |          |              |              |                              | We're going here because we wanted a quick quick snack at the beach. First time here and I                                                                                                          |

